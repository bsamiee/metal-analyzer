use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{
        LazyLock,
        atomic::{AtomicBool, Ordering},
    },
    time::SystemTime,
};

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::{definition::AstIndex, vfs::normalized_path};

const CACHE_SCHEMA_VERSION: u32 = 5;
const STAMP_CACHE_MAX_ENTRIES: usize = 8192;
static WATCHER_ACTIVE: AtomicBool = AtomicBool::new(false);
static STAMP_CACHE: LazyLock<DashMap<PathBuf, Option<InputStamp>>> = LazyLock::new(DashMap::new);

#[derive(Debug, Serialize, Deserialize)]
struct CachedAstIndex<K, T> {
    schema_version: u32,
    source_file: String,
    key: K,
    index: T,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub(crate) struct InputStamp {
    modified: SystemTime,
    length: u64,
}

impl InputStamp {
    fn read_uncached(path: &Path) -> Option<Self> {
        path.metadata()
            .ok()
            .and_then(|metadata| Some(Self { modified: metadata.modified().ok()?, length: metadata.len() }))
    }

    fn read(path: &Path) -> Option<Self> {
        if !WATCHER_ACTIVE.load(Ordering::Relaxed) {
            return Self::read_uncached(path);
        }
        if let Some(cached) = STAMP_CACHE.get(path) {
            return cached.value().clone();
        }
        let stamp = Self::read_uncached(path);
        if STAMP_CACHE.len() >= STAMP_CACHE_MAX_ENTRIES {
            STAMP_CACHE.clear();
        }
        STAMP_CACHE.insert(path.to_path_buf(), stamp.clone());
        stamp
    }

    pub(crate) fn set_watcher_active(active: bool) {
        WATCHER_ACTIVE.store(active, Ordering::Relaxed);
        if !active {
            STAMP_CACHE.clear();
        }
    }

    pub(crate) fn invalidate(paths: &BTreeSet<PathBuf>) {
        paths.iter().for_each(|path| {
            STAMP_CACHE.remove(path);
        });
    }

    pub(crate) fn clear_cache() {
        STAMP_CACHE.clear();
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct IndexKey {
    pub(super) source_hash: String,
    arguments_hash: String,
    inputs: BTreeMap<PathBuf, Option<InputStamp>>,
}

impl IndexKey {
    pub(super) fn new(source_hash: String, arguments: &[String], toolchain_signature: Option<&str>) -> Self {
        let environment = (
            toolchain_signature,
            std::env::var("SDKROOT").ok(),
            std::env::var("DEVELOPER_DIR").ok(),
            std::env::var("TOOLCHAINS").ok(),
            std::env::var("MACOSX_DEPLOYMENT_TARGET").ok(),
            arguments,
        );
        Self {
            source_hash,
            arguments_hash: stable_hash_hex(&serde_json::to_string(&environment).unwrap_or_default()),
            inputs: BTreeMap::new(),
        }
    }

    pub(super) fn track(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        for path in paths {
            let path = normalized_path(&path);
            self.inputs.entry(path.clone()).or_insert_with(|| InputStamp::read(&path));
        }
    }

    pub(super) fn is_current(&self) -> bool {
        self.inputs.iter().all(|(path, stamp)| InputStamp::read(path).as_ref() == stamp.as_ref())
    }

    pub(super) fn input_count(&self) -> usize {
        self.inputs.len()
    }

    pub(super) fn was_stable_since(&self, started: SystemTime) -> bool {
        self.inputs.values().flatten().all(|stamp| stamp.modified < started) && self.is_current()
    }

    pub(super) fn uses(&self, path: &Path) -> bool {
        self.inputs.contains_key(path)
    }

    pub(super) fn matches_hashes(&self, key: &Self) -> bool {
        self.source_hash == key.source_hash && self.arguments_hash == key.arguments_hash
    }

    pub(super) fn matches(&self, key: &Self) -> bool {
        self.matches_hashes(key) && self.is_current()
    }
}

pub(super) fn load(source_file: &Path, key: &IndexKey) -> Option<(IndexKey, AstIndex)> {
    load_from_root(&default_cache_dir(), source_file, key)
}

pub(super) fn save(source_file: &Path, key: &IndexKey, index: &AstIndex) {
    save_to_root(&default_cache_dir(), source_file, key, index);
}

fn load_from_root(root: &Path, source_file: &Path, key: &IndexKey) -> Option<(IndexKey, AstIndex)> {
    let cache_file = cache_file_path(root, source_file);
    let content = zstd::decode_all(std::fs::File::open(&cache_file).ok()?).ok()?;
    let payload = serde_json::from_slice::<CachedAstIndex<IndexKey, AstIndex>>(&content).ok()?;
    let valid = payload.schema_version == CACHE_SCHEMA_VERSION
        && payload.source_file == normalized_path_string(source_file)
        && payload.key.matches(key);
    if !valid {
        return None;
    }

    debug!("[index-cache] hit {}", source_file.display());
    Some((payload.key, payload.index))
}

fn save_to_root(root: &Path, source_file: &Path, key: &IndexKey, index: &AstIndex) {
    if std::fs::create_dir_all(root).is_err() {
        return;
    }

    let payload = CachedAstIndex {
        schema_version: CACHE_SCHEMA_VERSION,
        source_file: normalized_path_string(source_file),
        key,
        index,
    };
    let cache_file = cache_file_path(root, source_file);
    let _ = serde_json::to_vec(&payload)
        .map_err(std::io::Error::from)
        .and_then(|json| zstd::encode_all(json.as_slice(), zstd::DEFAULT_COMPRESSION_LEVEL))
        .and_then(|packed| std::fs::write(cache_file, packed));
}

fn default_cache_dir() -> PathBuf {
    crate::vfs::cache_dir().join("index-cache")
}

fn cache_file_path(
    root: &Path,
    source_file: &Path,
) -> PathBuf {
    let key = stable_hash_hex(&normalized_path_string(source_file));
    root.join(format!("{key}.json.zst"))
}

fn stable_hash_hex(input: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in input.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn normalized_path_string(path: &Path) -> String {
    dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()).display().to_string()
}

#[cfg(test)]
#[path = "../../tests/src/definition/index_cache_tests.rs"]
mod tests;
