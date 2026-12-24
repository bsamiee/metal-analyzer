use std::{path::{Path, PathBuf}, sync::atomic::{AtomicU64, Ordering}};

use tower_lsp::lsp_types::Url;
use tracing::{debug, warn};

use crate::metal::toolchain;

static NEXT_AST_DUMP_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
pub(crate) fn ast_dump_counter() -> u64 {
    NEXT_AST_DUMP_ID.load(Ordering::Relaxed)
}

pub(crate) fn run_ast_dump(
    source: &str,
    uri: &Url,
    inputs: &crate::metal::compiler::CompilerInputs,
) -> Option<(String, Vec<String>, Option<Vec<PathBuf>>)> {
    let tmp_dir = crate::vfs::temp_dir().join(format!("metal-analyzer-def-{}", std::process::id()));
    if std::fs::create_dir_all(&tmp_dir).is_err() {
        warn!("Failed to create temp dir for AST dump");
        return None;
    }

    let compilation_id = NEXT_AST_DUMP_ID.fetch_add(1, Ordering::Relaxed);
    let src_file = tmp_dir.join(format!("shader-{compilation_id}.metal"));

    let dep_file = src_file.with_extension("d");
    if std::fs::write(&src_file, inputs.prepare_source(source).as_bytes()).is_err() {
        warn!("Failed to write temp file for AST dump");
        let _ = std::fs::remove_dir(&tmp_dir);
        return None;
    }

    let mut args = vec![
        "-Xclang".to_string(),
        "-ast-dump=json".to_string(),
        "-fsyntax-only".to_string(),
        "-fno-color-diagnostics".to_string(),
        "-Wno-unneeded-internal-declaration".to_string(),
        "-MMD".to_string(),
        "-MP".to_string(),
        "-MF".to_string(),
        dep_file.display().to_string(),
        src_file.display().to_string(),
    ];
    args.extend_from_slice(&inputs.arguments);

    debug!("AST dump: metal {}", args.join(" "));

    let mut command = toolchain::metal_command();
    let output = match command.args(&args).output() {
        Ok(output) => output,
        Err(error) => {
            warn!("Failed to run AST dump: {error}");
            return None;
        },
    };

    let raw_tmp_file = src_file.display().to_string();
    let canonical_tmp_file = dunce::canonicalize(&src_file).ok().map(|path| path.display().to_string());
    let mut tmp_files = vec![raw_tmp_file];
    if let Some(canonical) = canonical_tmp_file
        && !tmp_files.contains(&canonical)
    {
        tmp_files.push(canonical);
    }

    let dependencies = std::fs::read_to_string(&dep_file).ok().map(|rules| {
        rules.lines().skip(1).filter_map(|line| line.strip_suffix(':')).map(make_path).collect()
    });
    let _ = std::fs::remove_file(&dep_file);
    let _ = std::fs::remove_file(&src_file);
    let _ = std::fs::remove_dir(&tmp_dir);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        for line in stderr.lines() {
            if line.contains("error:") {
                warn!("[ast-dump] compiler error: {line}");
            }
        }
        debug!("[ast-dump] exited with non-zero status (partial AST may still be usable)");
    }

    let stdout = String::from_utf8(output.stdout).ok()?;
    if stdout.is_empty() || !stdout.starts_with('{') {
        warn!("[ast-dump] produced no usable JSON for {uri}");
        return None;
    }

    debug!("[ast-dump] produced {} bytes of JSON for {uri}", stdout.len());

    Some((stdout, tmp_files, dependencies))
}

pub(crate) fn rewrite_includes(
    source: &str,
    base_dir: &std::path::Path,
    include_paths: &[String],
) -> String {
    let mut output = String::with_capacity(source.len());
    for line in source.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("#include")
            && let Some(start) = line.find('"')
            && let Some(end) = line[start + 1..].find('"')
        {
            let rel_path = &line[start + 1..start + 1 + end];
            if !std::path::Path::new(rel_path).is_absolute()
                && let Some(resolved) = resolve_quoted_include(rel_path, base_dir, include_paths)
            {
                output.push_str(&line[..start + 1]);
                output.push_str(&resolved.display().to_string());
                output.push_str(&line[start + 1 + end..]);
                output.push('\n');
                continue;
            }
        }
        output.push_str(line);
        output.push('\n');
    }
    output
}

// Resolve a `#include "rel"` against (a) the including file's directory, then
// (b) each non-framework `-I` root. Returning the first path that exists lets
// us rewrite the include to an absolute form before the source is copied into
// a temp shader, where relative `..` segments would otherwise point nowhere.
fn resolve_quoted_include(
    rel_path: &str,
    base_dir: &std::path::Path,
    include_paths: &[String],
) -> Option<std::path::PathBuf> {
    let primary = base_dir.join(rel_path);
    if primary.exists() {
        return Some(primary);
    }
    for include_path in include_paths {
        if include_path.starts_with(crate::metal::compiler::FRAMEWORK_DIR_PREFIX) {
            continue;
        }
        let candidate = std::path::Path::new(include_path).join(rel_path);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

// Clang's -MP writes one phony rule per dependency. Decode Make escaping
// without splitting the path on whitespace or interpreting drive colons.
fn make_path(rule: &str) -> PathBuf {
    let mut name = String::with_capacity(rule.len());
    let mut chars = rule.chars().peekable();
    while let Some(ch) = chars.next() {
        name.push(match (ch, chars.peek()) {
            ('\\', Some(' ' | '\t' | '#')) | ('$', Some('$')) => chars.next().unwrap_or(ch),
            _ => ch,
        });
    }
    let path = Path::new(&name);
    dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
#[path = "../../tests/src/definition/compiler_tests.rs"]
mod tests;
