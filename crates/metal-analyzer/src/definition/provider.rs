//! Definition provider implementation.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use dashmap::DashMap;
use tower_lsp::lsp_types::*;
use tracing::{debug, warn};

#[cfg(test)]
use crate::definition::precise_lookup::matches_position;
#[cfg(test)]
use crate::definition::system_lookup::{
    find_scoped_enum_member_offset, find_word_boundary_offset, should_fast_lookup_system_symbol,
    system_builtin_header_candidates,
};
use crate::{
    definition::{
        ast_index::AstIndex,
        clang_nodes::Node,
        compiler::run_ast_dump,
        fallback_lookup::{ref_site_to_location, resolve_by_name, resolve_from_project_index},
        index_cache::{self, IndexKey},
        indexer::build_index,
        perf::GotoDefPerf,
        precise_lookup::{resolve_local_template_parameter, resolve_precise, resolve_precise_def},
        project_graph::ProjectGraph,
        project_index::ProjectIndex,
        symbol_def::SymbolDef,
        symbol_text::line_chars_and_cursor,
        system_lookup::{resolve_fast_system_symbol_location, resolve_system_header_symbol_location},
        utils::{def_to_location, is_system_header, paths_match},
    },
    ide::navigation::{IdeLocation, IdePosition, IdeRange, NavigationTarget},
    metal::{
        builtins::{BuiltinKind, lookup as lookup_builtin},
        compiler::MetalCompiler,
    },
    syntax::{SyntaxTree, helpers},
    text_pos::utf16_column_of_byte_offset,
    vfs::FileId,
};

/// Provides go-to-definition by querying the Metal compiler's AST.
///
/// Maintains a per-document cache of parsed AST indices so that repeated
/// jumps within the same file are instant.
pub struct DefinitionProvider {
    build_locks: DashMap<FileId, Arc<std::sync::Mutex<()>>>,
    compiler: Arc<MetalCompiler>,
    project_index: Arc<ProjectIndex>,
    project_graph: Arc<ProjectGraph>,
    project_graph_depth: AtomicUsize,
    project_graph_max_nodes: AtomicUsize,
    goto_def_perf: GotoDefPerf,
}

impl Default for DefinitionProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl DefinitionProvider {
    pub fn new() -> Self {
        Self::with_compiler(Arc::new(MetalCompiler::new()))
    }

    pub(crate) fn with_compiler(compiler: Arc<MetalCompiler>) -> Self {
        Self {
            build_locks: DashMap::new(),
            compiler,
            project_index: Arc::new(ProjectIndex::new()),
            project_graph: Arc::new(ProjectGraph::new()),
            project_graph_depth: AtomicUsize::new(3),
            project_graph_max_nodes: AtomicUsize::new(256),
            goto_def_perf: GotoDefPerf::default(),
        }
    }

    pub fn project_index(&self) -> &ProjectIndex {
        &self.project_index
    }

    pub fn log_perf_summary(&self) {
        self.goto_def_perf.log_summary();
    }

    pub fn configure_project_graph_scope(
        &self,
        depth: usize,
        max_nodes: usize,
    ) {
        self.project_graph_depth.store(depth, Ordering::Relaxed);
        self.project_graph_max_nodes.store(max_nodes, Ordering::Relaxed);
    }

    pub fn index_workspace_file(
        &self,
        path: &std::path::Path,
        include_paths: &[String],
    ) -> bool {
        let source = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(_) => return false,
        };
        let uri = match Url::from_file_path(path) {
            Ok(u) => u,
            Err(_) => return false,
        };
        let file_id = FileId::from_url(&uri);
        self.with_build_lock(&file_id, || {
            let (index, _, key) = self.load_index(&uri, &source, include_paths, &|| false)?;
            if let Some(key) = key {
                self.project_index.update_file(path.to_path_buf(), key, index);
            }
            Some(())
        })
        .is_some()
    }

    pub fn begin_document(
        &self,
        uri: &Url,
        source: &str,
    ) -> u64 {
        self.project_index.begin_document(FileId::from_url(uri), content_hash(source))
    }

    pub fn document_revision(
        &self,
        uri: &Url,
        source: &str,
    ) -> Option<u64> {
        self.project_index.document_revision(&FileId::from_url(uri), &content_hash(source))
    }

    pub fn is_document_revision(
        &self,
        uri: &Url,
        revision: u64,
    ) -> bool {
        self.project_index.is_document_revision(&FileId::from_url(uri), revision)
    }

    pub fn index_document(
        &self,
        uri: &Url,
        source: &str,
        include_paths: &[String],
    ) {
        let revision = self.begin_document(uri, source);
        self.index_revision(uri, source, include_paths, revision);
    }

    pub(crate) fn index_revision(
        &self,
        uri: &Url,
        source: &str,
        include_paths: &[String],
        revision: u64,
    ) -> bool {
        self.load_document_index(uri, source, include_paths, Some(revision), &|| false).is_some()
    }

    pub fn evict(
        &self,
        uri: &Url,
    ) {
        self.project_index.finish_document(FileId::from_url(uri));
    }

    pub fn get_cached_index(
        &self,
        uri: &Url,
    ) -> Option<Arc<AstIndex>> {
        self.project_index.document_index(&FileId::from_url(uri))
    }

    pub fn provide(
        &self,
        uri: &Url,
        position: Position,
        source: &str,
        include_paths: &[String],
        snapshot: &SyntaxTree,
        is_cancelled: impl Fn() -> bool,
    ) -> Option<NavigationTarget> {
        let started = std::time::Instant::now();
        let mut index_source: Option<&'static str> = None;
        let result =
            self.provide_inner(uri, position, source, include_paths, snapshot, &mut index_source, &is_cancelled);
        self.goto_def_perf.record(started.elapsed(), index_source, result.is_some());
        result
    }

    fn provide_inner(
        &self,
        uri: &Url,
        position: Position,
        source: &str,
        include_paths: &[String],
        snapshot: &SyntaxTree,
        index_source: &mut Option<&'static str>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Option<NavigationTarget> {
        let (include_info, word) = {
            let root = snapshot.root();
            let include_info = helpers::include_at_position(&root, source, position)
                .or_else(|| helpers::include_at_position_text_fallback(source, position));
            let word = helpers::navigation_word_at_position(&root, source, position);
            (include_info, word)
        };

        // TIER-0: Handle #include directives
        if let Some((path, is_system)) = include_info {
            debug!("Go-to-definition for include: {path} (system={is_system})");

            let check_path = |p: std::path::PathBuf| -> Option<NavigationTarget> {
                if p.exists() {
                    return Some(NavigationTarget::Single(IdeLocation::new(p, IdeRange::default())));
                }
                None
            };

            for dir in include_paths {
                if let Some(framework_root) = dir.strip_prefix(crate::metal::compiler::FRAMEWORK_DIR_PREFIX) {
                    if is_system {
                        if let Some(resolved) = crate::server::header_owners::resolve_framework_include(framework_root, &path) {
                            if let Some(loc) = check_path(resolved) {
                                return Some(loc);
                            }
                        }
                    }
                } else {
                    let dir_path = std::path::Path::new(dir);
                    if let Some(loc) = check_path(dir_path.join(&path)) {
                        return Some(loc);
                    }
                    if is_system && let Some(loc) = check_path(dir_path.join("metal").join(&path)) {
                        return Some(loc);
                    }
                }
            }

            if !is_system
                && let Ok(current_path) = uri.to_file_path()
                && let Some(parent) = current_path.parent()
                && let Some(loc) = check_path(parent.join(&path))
            {
                return Some(loc);
            }
        }

        // TIER-1: Extract the word at the cursor
        let word = word?;
        if word.is_empty() {
            return None;
        }
        if is_non_navigable_symbol(word.as_str()) {
            debug!("[goto-def] skipping non-navigable symbol: {word}");
            return None;
        }
        debug!("[goto-def] word={word} at {}:{}", position.line, position.character);

        let source_path = uri.to_file_path().ok();
        let source_file = source_path.as_ref().map(|path| path.display().to_string()).unwrap_or_default();
        let source_file_id = source_path.as_ref().map(|path| FileId::from_path(path));

        if let Some(result) = resolve_local_template_parameter(uri, snapshot, source, position, &word) {
            debug!("[goto-def] TIER-1 (local template param): hit");
            return Some(result);
        }

        // TIER-2: Fast system-header path for obvious Metal SDK symbols
        if let Some(result) = resolve_fast_system_symbol_location(source, position, &word, include_paths) {
            debug!("[goto-def] TIER-2 (system header fast path): hit");
            return Some(result);
        }

        // TIER-4: AST-based resolution (scope-aware via Clang)
        if let Some((index, load_source)) = self.load_or_build_index(uri, source, include_paths, is_cancelled) {
            *index_source = Some(load_source.as_str());
            debug!("[goto-def] AST index source: {}", load_source.as_str());

            if let Some(def) = resolve_precise(&index, &source_file, position, &word) {
                debug!("[goto-def] TIER-4 (AST precise): hit");
                return Some(def);
            }
            debug!("[goto-def] TIER-4 (AST precise): miss for {word}, trying ranked fallback");

            // TIER-5: AST by-name fallback with ranking
            if let Some(result) = resolve_by_name(&index, &source_file, source, position, &word) {
                debug!("[goto-def] TIER-5 (AST by-name): hit");
                return Some(result);
            }
            debug!("[goto-def] TIER-5 (AST by-name): miss/ambiguous for {word}");
        } else {
            debug!("[goto-def] AST index unavailable for {uri}; trying fallback tiers");
        }

        // TIER-6: Project-wide index: cross-file definition lookup by name
        if let Some(result) = resolve_from_project_index(
            &self.project_index,
            &self.project_graph,
            &source_file,
            source_file_id.as_ref(),
            self.project_graph_depth.load(Ordering::Relaxed),
            self.project_graph_max_nodes.load(Ordering::Relaxed),
            &word,
            position,
        ) {
            debug!("[goto-def] TIER-6 (project index): hit");
            return Some(result);
        }

        // TIER-7: Builtin/system fallback: map known Metal builtins to SDK headers
        if let Some(result) = resolve_builtin_symbol_location(&word, include_paths) {
            debug!("[goto-def] TIER-7 (system builtin header): hit");
            return Some(result);
        }

        // TIER-8: Macro fallback: search for `#define <word>` in the current file
        if let Some(result) = resolve_macro_definition(uri, source, &word) {
            debug!("[goto-def] TIER-8 (macro fallback): hit");
            return Some(result);
        }

        debug!("[goto-def] no definition found for {word}");
        None
    }

    pub fn provide_declaration(
        &self,
        uri: &Url,
        position: Position,
        source: &str,
        include_paths: &[String],
        snapshot: &SyntaxTree,
    ) -> Option<NavigationTarget> {
        let word = {
            let root = snapshot.root();
            helpers::navigation_word_at_position(&root, source, position)
        }?;

        if word.is_empty() {
            return None;
        }
        if is_non_navigable_symbol(word.as_str()) {
            return None;
        }

        let (index, load_source) = self.load_or_build_index(uri, source, include_paths, &|| false)?;
        debug!("[goto-declaration] AST index source: {}", load_source.as_str());

        let declarations = index.get_declarations(&word);
        if declarations.is_empty() {
            return self.provide(uri, position, source, include_paths, snapshot, || false);
        }

        let locations: Vec<IdeLocation> = declarations.iter().filter_map(|d| def_to_location(d)).collect();

        NavigationTarget::from_locations(locations)
    }

    pub fn provide_type_definition(
        &self,
        uri: &Url,
        position: Position,
        source: &str,
        include_paths: &[String],
        snapshot: &SyntaxTree,
    ) -> Option<NavigationTarget> {
        let word = {
            let root = snapshot.root();
            helpers::navigation_word_at_position(&root, source, position)
        }?;

        if word.is_empty() {
            return None;
        }
        if is_non_navigable_symbol(word.as_str()) {
            return None;
        }

        let (index, load_source) = self.load_or_build_index(uri, source, include_paths, &|| false)?;
        debug!("[goto-type-definition] AST index source: {}", load_source.as_str());

        let source_file = uri.to_file_path().ok().map(|p| p.display().to_string()).unwrap_or_default();

        if let Some(def) = resolve_precise_def(&index, &source_file, position, &word)
            && let Some(type_def) = index.get_type_definition(def)
        {
            return def_to_location(type_def).map(NavigationTarget::Single);
        }

        let indices = index.name_to_defs.get(&word)?;
        let candidates: Vec<&SymbolDef> = indices
            .iter()
            .map(|&i| &index.defs[i])
            .filter(|d| matches!(d.kind.as_str(), "CXXRecordDecl" | "TypedefDecl" | "TypeAliasDecl" | "EnumDecl"))
            .collect();
        if candidates.is_empty() {
            return None;
        }

        let locations: Vec<IdeLocation> = candidates.iter().filter_map(|d| def_to_location(d)).collect();
        NavigationTarget::from_locations(locations)
    }

    pub fn provide_implementation(
        &self,
        uri: &Url,
        position: Position,
        source: &str,
        include_paths: &[String],
        snapshot: &SyntaxTree,
    ) -> Option<NavigationTarget> {
        let word = {
            let root = snapshot.root();
            helpers::navigation_word_at_position(&root, source, position)
        }?;

        if word.is_empty() {
            return None;
        }
        if is_non_navigable_symbol(word.as_str()) {
            return None;
        }

        let (index, load_source) = self.load_or_build_index(uri, source, include_paths, &|| false)?;
        debug!("[goto-implementation] AST index source: {}", load_source.as_str());

        let source_file = uri.to_file_path().ok().map(|p| p.display().to_string()).unwrap_or_default();

        let indices = index.name_to_defs.get(&word)?;

        let candidates: Vec<&SymbolDef> = indices
            .iter()
            .map(|&i| &index.defs[i])
            .filter(|d| {
                d.is_definition
                    && matches!(d.kind.as_str(), "FunctionDecl" | "CXXMethodDecl")
                    && !d.file.is_empty()
                    && d.line > 0
            })
            .collect();

        if candidates.is_empty() {
            return None;
        }

        let user_candidates: Vec<&SymbolDef> =
            candidates.iter().copied().filter(|d| !is_system_header(&d.file)).collect();
        let pool = if !user_candidates.is_empty() {
            &user_candidates
        } else {
            &candidates
        };

        let same_file: Vec<&SymbolDef> = pool.iter().copied().filter(|d| paths_match(&d.file, &source_file)).collect();
        let pool = if !same_file.is_empty() {
            &same_file
        } else {
            pool
        };

        let locations: Vec<IdeLocation> = pool.iter().filter_map(|d| def_to_location(d)).collect();
        NavigationTarget::from_locations(locations)
    }

    pub fn provide_references(
        &self,
        uri: &Url,
        position: Position,
        source: &str,
        include_paths: &[String],
        snapshot: &SyntaxTree,
        include_declaration: bool,
    ) -> Option<Vec<IdeLocation>> {
        let word = {
            let root = snapshot.root();
            helpers::navigation_word_at_position(&root, source, position)
        }?;

        if word.is_empty() {
            return None;
        }
        if is_non_navigable_symbol(word.as_str()) {
            return None;
        }

        let (index, load_source) = self.load_or_build_index(uri, source, include_paths, &|| false)?;
        debug!("[references] AST index source: {}", load_source.as_str());

        let source_file = uri.to_file_path().ok().map(|p| p.display().to_string()).unwrap_or_default();

        let target_id = if let Some(def) = resolve_precise_def(&index, &source_file, position, &word) {
            Some(def.id.clone())
        } else {
            index.name_to_defs.get(&word)?.first().map(|&idx| index.defs[idx].id.clone())
        }?;

        let mut locations = Vec::new();
        let mut seen = std::collections::HashSet::new();

        if include_declaration
            && let Some(&def_idx) = index.id_to_def.get(&target_id)
            && let Some(loc) = def_to_location(&index.defs[def_idx])
        {
            seen.insert((loc.file_path.clone(), loc.range.start.line, loc.range.start.character));
            locations.push(loc);
        }

        for ref_site in index.get_references(&target_id) {
            if let Some(loc) = ref_site_to_location(ref_site) {
                let key = (loc.file_path.clone(), loc.range.start.line, loc.range.start.character);
                if seen.insert(key) {
                    locations.push(loc);
                }
            }
        }

        if include_declaration {
            for def in self.project_index.find_definitions(&word) {
                if let Some(loc) = def_to_location(&def) {
                    let key = (loc.file_path.clone(), loc.range.start.line, loc.range.start.character);
                    if seen.insert(key) {
                        locations.push(loc);
                    }
                }
            }
        }

        for ref_site in self.project_index.find_references_by_name(&word) {
            if let Some(loc) = ref_site_to_location(&ref_site) {
                let key = (loc.file_path.clone(), loc.range.start.line, loc.range.start.character);
                if seen.insert(key) {
                    locations.push(loc);
                }
            }
        }

        if locations.is_empty() {
            None
        } else {
            Some(locations)
        }
    }

    pub fn prepare_rename(
        &self,
        uri: &Url,
        position: Position,
        source: &str,
        _include_paths: &[String],
        snapshot: &SyntaxTree,
    ) -> Option<IdeRange> {
        let word = {
            let root = snapshot.root();
            helpers::navigation_word_at_position(&root, source, position)
        }?;

        if word.is_empty() {
            return None;
        }
        if is_non_navigable_symbol(word.as_str()) {
            return None;
        }

        if self.document_revision(uri, source).is_some()
            && let Some(index) = self.get_cached_index(uri)
        {
            let source_file = uri.to_file_path().ok().map(|p| p.display().to_string()).unwrap_or_default();

            if let Some(def) = resolve_precise_def(&index, &source_file, position, &word)
                && is_system_header(&def.file)
            {
                return None;
            }
        }

        helpers::word_at_position_text_fallback(source, position).and_then(|_w| {
            let (chars, cursor) = line_chars_and_cursor(source, position)?;
            let mut start = cursor;
            let mut end = start;

            while start > 0 && (chars[start - 1].is_alphanumeric() || chars[start - 1] == '_') {
                start -= 1;
            }
            while end < chars.len() && (chars[end].is_alphanumeric() || chars[end] == '_') {
                end += 1;
            }

            if start < end {
                let start_utf16: u32 = chars[..start].iter().map(|c| c.len_utf16() as u32).sum();
                let end_utf16: u32 = chars[..end].iter().map(|c| c.len_utf16() as u32).sum();
                Some(IdeRange::new(
                    IdePosition::new(position.line, start_utf16),
                    IdePosition::new(position.line, end_utf16),
                ))
            } else {
                None
            }
        })
    }

    fn load_or_build_index(
        &self,
        uri: &Url,
        source: &str,
        include_paths: &[String],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Option<(Arc<AstIndex>, IndexLoadSource)> {
        let revision = self.document_revision(uri, source);
        self.load_document_index(uri, source, include_paths, revision, is_cancelled)
    }

    fn load_document_index(
        &self,
        uri: &Url,
        source: &str,
        include_paths: &[String],
        revision: Option<u64>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Option<(Arc<AstIndex>, IndexLoadSource)> {
        let file_id = FileId::from_url(uri);
        let cancelled = || {
            is_cancelled()
                || revision.is_some_and(|revision| !self.project_index.is_document_revision(&file_id, revision))
        };
        if cancelled() {
            return None;
        }
        self.with_build_lock(&file_id, || {
            let (index, origin, key) = self.load_index(uri, source, include_paths, &cancelled)?;
            if cancelled() {
                return None;
            }
            if let Some((revision, key)) = revision.zip(key)
                && !self.project_index.update_document(&file_id, revision, key, Arc::clone(&index))
            {
                return None;
            }
            Some((index, origin))
        })
    }

    fn load_index(
        &self,
        uri: &Url,
        source: &str,
        include_paths: &[String],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Option<(Arc<AstIndex>, IndexLoadSource, Option<IndexKey>)> {
        if is_cancelled() {
            return None;
        }

        let file_id = FileId::from_url(uri);
        let source_path = uri.to_file_path().ok();
        if let Some(path) = source_path.as_ref() {
            self.project_graph.update_file(path, source, include_paths);
        }

        let inputs = self.compiler.compiler_inputs(uri.as_str(), include_paths);
        let mut key = IndexKey::new(content_hash(source), &inputs.arguments, inputs.toolchain_signature.as_deref());
        if let Some((matched_key, index)) = self.project_index.cached_index(&file_id, &key) {
            return Some((index, IndexLoadSource::Memory, Some(matched_key)));
        }
        if let Some(path) = source_path.as_ref()
            && let Some((matched_key, index)) = index_cache::load(path, &key)
        {
            return (!is_cancelled()).then(|| (Arc::new(index), IndexLoadSource::Disk, Some(matched_key)));
        }

        if is_cancelled() {
            return None;
        }
        key.track(inputs.files.iter().cloned());
        let started = std::time::SystemTime::now();
        let (ast_json, tmp_files, dependencies) = run_ast_dump(source, uri, &inputs)?;
        if is_cancelled() {
            return None;
        }
        let key = dependencies.and_then(|dependencies| {
            key.track(dependencies);
            key.was_stable_since(started).then_some(key)
        });

        let root: Node = match parse_ast_json(&ast_json) {
            Ok(v) => v,
            Err(error) => {
                warn!("Failed to parse AST JSON: {error}");
                return None;
            },
        };

        drop(ast_json);
        if is_cancelled() {
            return None;
        }
        let source_name = source_path.as_ref().map(|path| path.to_string_lossy());
        let index = build_index(&root, &tmp_files, source_name.as_deref());
        if let Some((path, key)) = source_path.as_deref().zip(key.as_ref()) {
            index_cache::save(path, key, &index);
        }
        debug!("[index-cache] indexed {uri} with {} tracked inputs", key.as_ref().map_or(0, IndexKey::input_count));
        Some((Arc::new(index), IndexLoadSource::AstDump, key))
    }

    pub(crate) fn invalidate_dependents(
        &self,
        changed: &std::collections::BTreeSet<std::path::PathBuf>,
    ) -> Vec<(std::path::PathBuf, bool)> {
        self.project_index.invalidate_dependents(changed)
    }

    fn with_build_lock<T>(
        &self,
        file_id: &FileId,
        load: impl FnOnce() -> T,
    ) -> T {
        let lock =
            self.build_locks.entry(file_id.clone()).or_insert_with(|| Arc::new(std::sync::Mutex::new(()))).clone();
        let result = {
            let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            load()
        };
        drop(lock);
        self.build_locks.remove_if(file_id, |_, lock| Arc::strong_count(lock) == 1);
        result
    }
}

#[derive(Copy, Clone, Debug)]
enum IndexLoadSource {
    Memory,
    Disk,
    AstDump,
}

impl IndexLoadSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::Disk => "disk",
            Self::AstDump => "ast_dump",
        }
    }
}

fn is_non_navigable_symbol(word: &str) -> bool {
    matches!(word, "static_cast" | "dynamic_cast" | "reinterpret_cast" | "const_cast")
}

fn is_builtin_navigation_candidate(word: &str) -> bool {
    let Some(entry) = lookup_builtin(word) else {
        return false;
    };
    !matches!(entry.kind, BuiltinKind::Keyword | BuiltinKind::Snippet)
}

fn resolve_builtin_symbol_location(
    word: &str,
    include_paths: &[String],
) -> Option<NavigationTarget> {
    if !is_builtin_navigation_candidate(word) {
        return None;
    }

    resolve_system_header_symbol_location(word, include_paths)
}

fn resolve_macro_definition(
    uri: &Url,
    source: &str,
    word: &str,
) -> Option<NavigationTarget> {
    let file_path = uri.to_file_path().ok()?;
    let pattern = format!("#define {word}");
    for (line_idx, line) in source.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with(&pattern) {
            let col = line.find(&pattern).unwrap_or(0) + "#define ".len();
            let start_col = utf16_column_of_byte_offset(line, col);
            let end_col = utf16_column_of_byte_offset(line, col + word.len());
            let range =
                IdeRange::new(IdePosition::new(line_idx as u32, start_col), IdePosition::new(line_idx as u32, end_col));
            return Some(NavigationTarget::Single(IdeLocation::new(file_path.clone(), range)));
        }
    }
    None
}

fn content_hash(source: &str) -> String {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);
    format!("{:x}", hasher.finish())
}

// Clang's `-ast-dump=json` for large Metal kernels nests expression trees
// deeper than serde_json's default 128-level recursion cap. Disable the cap
// and route through serde_stacker so deep recursion grows the stack on demand
// instead of blowing it.
fn parse_ast_json(json: &str) -> serde_json::Result<Node> {
    use serde::Deserialize;
    let mut deserializer = serde_json::Deserializer::from_str(json);
    deserializer.disable_recursion_limit();
    let deserializer = serde_stacker::Deserializer::new(&mut deserializer);
    Node::deserialize(deserializer)
}

#[cfg(test)]
#[path = "../../tests/src/definition/provider_tests.rs"]
mod tests;
