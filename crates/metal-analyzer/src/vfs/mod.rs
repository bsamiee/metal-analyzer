use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tower_lsp::lsp_types::Url;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FileId(String);

impl FileId {
    pub fn from_path(path: &Path) -> Self {
        Self(normalized_path(path).display().to_string())
    }

    pub fn from_url(url: &Url) -> Self {
        if let Ok(path) = url.to_file_path() {
            return Self::from_path(&path);
        }
        Self(url.as_str().to_owned())
    }

    pub fn from_source_path(path: &str) -> Option<Self> {
        if path.is_empty() {
            return None;
        }
        Some(Self::from_path(Path::new(path)))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for FileId {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

pub fn normalized_path(path: &Path) -> PathBuf {
    dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Folder for the index cache and log: `$METAL_ANALYZER_CACHE_DIR`, `$XDG_CACHE_HOME/metal-analyzer`, `~/.cache/metal-analyzer`, else the temporary folder.
pub fn cache_dir() -> PathBuf {
    let folder = |name: &str| std::env::var_os(name).map(PathBuf::from).filter(|dir| dir.is_absolute());
    folder("METAL_ANALYZER_CACHE_DIR").unwrap_or_else(|| {
        folder("XDG_CACHE_HOME")
            .or_else(|| std::env::home_dir().map(|home| home.join(".cache")))
            .unwrap_or_else(temp_dir)
            .join("metal-analyzer")
    })
}

pub fn temp_dir() -> PathBuf {
    let dir = std::env::temp_dir();
    if cfg!(windows) {
        normalized_path(&dir)
    } else {
        dir
    }
}

#[cfg(test)]
#[path = "../../tests/src/vfs/vfs_tests.rs"]
mod tests;
