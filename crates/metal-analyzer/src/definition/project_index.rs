use std::{
    collections::{BTreeSet, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use dashmap::{DashMap, mapref::entry::Entry};

use crate::{
    definition::{
        ast_index::AstIndex, index_cache::{IndexKey, InputStamp}, ref_site::RefSite, symbol_def::SymbolDef, utils::is_system_header,
    },
    vfs::FileId,
};

/// Project-wide symbol index built from AST dumps of all `.metal` files
/// in the workspace.
///
/// Each file gets its own [`AstIndex`]; cross-file queries iterate over
/// all of them. Since Clang node IDs are per-translation-unit, cross-file
/// lookups use symbol *names* rather than IDs.
pub struct ProjectIndex {
    files: DashMap<FileId, ProjectFileIndex>,
    next_revision: AtomicU64,
}

#[derive(Default)]
struct ProjectFileIndex {
    workspace: Option<(IndexKey, Arc<AstIndex>)>,
    document: Option<DocumentIndex>,
}

struct DocumentIndex {
    revision: u64,
    source_hash: String,
    index: Option<(IndexKey, Arc<AstIndex>)>,
}

impl ProjectFileIndex {
    fn index(&self) -> Option<&AstIndex> {
        self.document
            .as_ref()
            .and_then(|document| document.index.as_ref())
            .or(self.workspace.as_ref())
            .map(|(_, index)| index.as_ref())
    }
}

impl Default for ProjectIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl ProjectIndex {
    pub fn new() -> Self {
        Self {
            files: DashMap::new(),
            next_revision: AtomicU64::new(0),
        }
    }

    pub(super) fn update_file(
        &self,
        path: PathBuf,
        key: IndexKey,
        index: Arc<AstIndex>,
    ) {
        self.files.entry(FileId::from_path(&path)).or_default().workspace = Some((key, index));
    }

    pub(super) fn begin_document(
        &self,
        file_id: FileId,
        source_hash: String,
    ) -> u64 {
        let revision = self.next_revision.fetch_add(1, Ordering::Relaxed);
        self.files.entry(file_id).or_default().document = Some(DocumentIndex {
            revision,
            source_hash,
            index: None,
        });
        revision
    }

    pub(super) fn finish_document(
        &self,
        file_id: FileId,
    ) {
        if let Entry::Occupied(mut entry) = self.files.entry(file_id) {
            if entry.get().workspace.is_some() {
                entry.get_mut().document = None;
            } else {
                entry.remove();
            }
        }
    }

    pub(super) fn document_revision(
        &self,
        file_id: &FileId,
        source_hash: &str,
    ) -> Option<u64> {
        let file = self.files.get(file_id)?;
        let document = file.document.as_ref()?;
        (document.source_hash == source_hash).then_some(document.revision)
    }

    pub(super) fn is_document_revision(
        &self,
        file_id: &FileId,
        revision: u64,
    ) -> bool {
        self.files
            .get(file_id)
            .is_some_and(|file| file.document.as_ref().is_some_and(|document| document.revision == revision))
    }

    pub(super) fn cached_index(
        &self,
        file_id: &FileId,
        key: &IndexKey,
    ) -> Option<(IndexKey, Arc<AstIndex>)> {
        let candidates: Vec<_> = {
            let file = self.files.get(file_id)?;
            [file.document.as_ref().and_then(|d| d.index.as_ref()), file.workspace.as_ref()]
                .into_iter()
                .flatten()
                .filter(|(cached_key, _)| cached_key.matches_hashes(key))
                .map(|(cached_key, index)| (cached_key.clone(), Arc::clone(index)))
                .collect()
        };
        candidates.into_iter().find(|(cached_key, _)| cached_key.is_current())
    }

    pub(super) fn document_index(
        &self,
        file_id: &FileId,
    ) -> Option<Arc<AstIndex>> {
        let candidate = {
            let file = self.files.get(file_id)?;
            let document = file.document.as_ref()?;
            document
                .index
                .as_ref()
                .or_else(|| file.workspace.as_ref().filter(|(key, _)| key.source_hash == document.source_hash))
                .map(|(key, index)| (key.clone(), Arc::clone(index)))
        };
        candidate.filter(|(key, _)| key.is_current()).map(|(_, index)| index)
    }

    pub(super) fn invalidate_dependents(&self, changed: &BTreeSet<PathBuf>) -> Vec<(PathBuf, bool)> {
        InputStamp::invalidate(changed);
        let uses_changed = |(key, _): &(IndexKey, Arc<AstIndex>)| changed.iter().any(|path| key.uses(path));
        // Collect candidate keys under read guards, then stat outside all DashMap locks.
        let candidates: Vec<_> = self
            .files
            .iter()
            .filter_map(|file| {
                let workspace = file.workspace.as_ref().filter(|entry| uses_changed(entry)).map(|(key, _)| key.clone());
                let document = file
                    .document
                    .as_ref()
                    .and_then(|doc| doc.index.as_ref())
                    .filter(|entry| uses_changed(entry))
                    .map(|(key, _)| key.clone());
                (workspace.is_some() || document.is_some()).then(|| (file.key().clone(), workspace, document))
            })
            .collect();
        candidates
            .into_iter()
            .filter_map(|(file_id, workspace_key, document_key)| {
                let workspace = workspace_key.is_some_and(|key| !key.is_current());
                let document = document_key.is_some_and(|key| !key.is_current());
                if !workspace && !document {
                    return None;
                }
                let mut file = self.files.get_mut(&file_id)?;
                if workspace {
                    file.workspace = None;
                }
                if let Some(doc) = file.document.as_mut() {
                    doc.revision = self.next_revision.fetch_add(1, Ordering::Relaxed);
                    doc.index = None;
                }
                Some((PathBuf::from(file_id.as_str()), workspace))
            })
            .collect()
    }

    pub(super) fn update_document(
        &self,
        file_id: &FileId,
        revision: u64,
        key: IndexKey,
        index: Arc<AstIndex>,
    ) -> bool {
        let Some(mut file) = self.files.get_mut(file_id) else {
            return false;
        };
        let Some(document) = file.document.as_mut().filter(|document| document.revision == revision) else {
            return false;
        };
        document.index = Some((key, index));
        true
    }

    pub fn remove_file(
        &self,
        path: &Path,
    ) {
        let file_id = FileId::from_path(path);
        self.files.remove(&file_id);
    }

    pub fn file_count(&self) -> usize {
        self.files.iter().filter(|file| file.workspace.is_some()).count()
    }

    /// Find definitions by name across all indexed files.
    ///
    /// Results are sorted: user files before system headers, definitions
    /// before forward declarations.
    pub fn find_definitions(
        &self,
        name: &str,
    ) -> Vec<SymbolDef> {
        self.find_definitions_where(name, |_| true)
    }

    /// Find definitions by name in a scoped subset of files.
    pub fn find_definitions_in_files(
        &self,
        name: &str,
        file_scope: &HashSet<FileId>,
    ) -> Vec<SymbolDef> {
        self.find_definitions_where(name, |file_id| file_scope.contains(file_id))
    }

    fn find_definitions_where(
        &self,
        name: &str,
        contains: impl Fn(&FileId) -> bool,
    ) -> Vec<SymbolDef> {
        let mut results = Vec::new();
        for file in self.files.iter().filter(|file| contains(file.key())) {
            if let Some(index) = file.index()
                && let Some(indices) = index.name_to_defs.get(name)
            {
                results.extend(
                    indices.iter().map(|&i| &index.defs[i]).filter(|def| !def.file.is_empty() && def.line > 0).cloned(),
                );
            }
        }
        results.sort_by(|a, b| {
            let a_sys = is_system_header(&a.file);
            let b_sys = is_system_header(&b.file);
            a_sys.cmp(&b_sys).then_with(|| b.is_definition.cmp(&a.is_definition))
        });
        results
    }

    /// Find all reference sites whose target name matches, across all files.
    pub fn find_references_by_name(
        &self,
        name: &str,
    ) -> Vec<RefSite> {
        let mut results = Vec::new();
        for entry in self.files.iter() {
            if let Some(index) = entry.index() {
                results.extend(
                    index.refs.iter().filter(|r| r.target_name == name && !r.file.is_empty() && r.line > 0).cloned(),
                );
            }
        }
        results
    }
}
