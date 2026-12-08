//! Creating and opening a store: the checks of a store name, an encoder identity and a
//! runtime release; a new store, empty or filled privately and then published; and an
//! existing store opened.

use std::fs;
use std::io;

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{EncoderIdentity, MemoryBudget, ProjectPaths};

use crate::{
    AddReport, MAX_NAME_BYTES, MAX_RELEASE_BYTES, Store, StoreError, VectorOrigin, failed, sqlite,
};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::{OLDEST_SCHEMA_VERSION, SCHEMA_VERSION};

fn validate_name(name: &str) -> Result<(), StoreError> {
    let usable = !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'));
    if usable {
        Ok(())
    } else {
        Err(StoreError::InvalidName {
            name: name.to_string(),
        })
    }
}

fn validate_identity(identity: &EncoderIdentity) -> Result<(), StoreError> {
    let detail = if identity.name.is_empty() {
        "the encoder name is empty"
    } else if identity.revision.is_empty() {
        "the encoder revision is empty"
    } else if identity.dimension == 0 {
        "the dimension is 0; a vector has at least one value"
    } else {
        return Ok(());
    };
    Err(StoreError::InvalidIdentity {
        detail: detail.to_string(),
    })
}

/// A release is 1 to [`MAX_RELEASE_BYTES`] visible ASCII characters (`1.9.0`).
fn validate_release(release: Option<&str>) -> Result<(), StoreError> {
    match release {
        Some(release)
            if release.is_empty()
                || release.len() > MAX_RELEASE_BYTES
                || !release.bytes().all(|byte| byte.is_ascii_graphic()) =>
        {
            Err(StoreError::InvalidIdentity {
                detail: format!(
                    "the runtime release {release:?} is not 1 to {MAX_RELEASE_BYTES} visible \
                     ASCII characters"
                ),
            })
        }
        _ => Ok(()),
    }
}

impl Store {
    /// Creates the store `name` for vectors of `origin`, as `stores/<name>.db` below the
    /// project root: the encoder identity, and the release of the AMD runtime the vectors
    /// are made under ([`VectorOrigin::made_under`]), or none
    /// ([`VectorOrigin::without_release`]).
    ///
    /// - A name that is not 1 to [`MAX_NAME_BYTES`] letters, digits, `.`, `_` or `-`, or
    ///   that starts with a dot, is [`StoreError::InvalidName`].
    /// - An identity with an empty name or revision or the dimension 0, and a release
    ///   that is not 1 to [`MAX_RELEASE_BYTES`] visible ASCII characters, is
    ///   [`StoreError::InvalidIdentity`].
    /// - When the file exists, whatever it holds, the result is [`StoreError::Exists`]
    ///   and the file is left unchanged.
    ///
    /// The name is taken by creating the empty file, which fails if another process got
    /// there first; tables and identity are then written in one transaction. After a
    /// failure the file is removed again. A process that is killed in between leaves an
    /// empty file, which [`Store::open`] reports as such.
    pub fn create(
        paths: &ProjectPaths,
        name: &str,
        origin: VectorOrigin<'_>,
    ) -> Result<Self, StoreError> {
        let VectorOrigin {
            identity,
            runtime_release,
        } = origin;
        validate_name(name)?;
        validate_identity(identity)?;
        validate_release(runtime_release)?;
        let directory = paths.stores_dir();
        let path = paths.store_path(name);
        fs::create_dir_all(&directory).map_err(|error| failed("creating", &directory, error))?;
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                return Err(StoreError::Exists {
                    name: name.to_string(),
                    at: path,
                });
            }
            Err(error) => return Err(failed("creating", &path, error)),
        }
        match sqlite::create(&path, identity, runtime_release, env!("CARGO_PKG_VERSION")) {
            Ok((connection, meta, format)) => Ok(Self {
                connection,
                name: name.to_string(),
                path,
                meta,
                format,
                indexed_text_bytes: 0,
            }),
            Err(detail) => {
                // Best effort: the failure itself is what the caller has to see.
                let _ = fs::remove_file(&path);
                Err(failed("creating the store", &path, detail))
            }
        }
    }

    /// Fill a new database privately and publish the completed SQLite file without
    /// replacing a destination that another writer may have created in the meantime.
    pub fn create_with_rows(
        paths: &ProjectPaths,
        name: &str,
        origin: VectorOrigin<'_>,
        rows: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<AddReport, StoreError> {
        validate_name(name)?;
        let directory = paths.stores_dir();
        fs::create_dir_all(&directory)
            .map_err(|e| failed("creating store directory", &directory, e))?;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let stage = loop {
            let candidate = directory.join(format!(
                ".fill-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            match fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(failed("creating private store stage", &candidate, e)),
            }
        };
        let private = ProjectPaths::new(&stage);
        let db = private.store_path(name);
        let destination = paths.store_path(name);
        let result = (|| {
            let mut store = Self::create(&private, name, origin)?;
            let report = store.add_with(rows, origin, budget)?;
            drop(store);
            fs::hard_link(&db, &destination).map_err(|e| {
                if e.kind() == io::ErrorKind::AlreadyExists {
                    StoreError::Exists {
                        name: name.into(),
                        at: destination.clone(),
                    }
                } else {
                    failed("publishing completed store", &destination, e)
                }
            })?;
            Ok(report)
        })();
        let _ = fs::remove_file(db);
        let _ = fs::remove_dir(private.stores_dir());
        let _ = fs::remove_dir(stage);
        result
    }

    /// Opens the store `name`.
    ///
    /// A file that is not there is [`StoreError::Missing`], naming the store and where
    /// it was expected. A file that is not a store of this tool and of a format from
    /// [`OLDEST_SCHEMA_VERSION`] to [`SCHEMA_VERSION`] is [`StoreError::Failed`]; it is
    /// not changed. A store of format 1, written before the runtime release was
    /// recorded, opens as a store without a release and stays usable as it was built;
    /// it is not migrated and nothing is written to it by opening it (see [`sqlite`]).
    pub fn open(paths: &ProjectPaths, name: &str) -> Result<Self, StoreError> {
        validate_name(name)?;
        let path = paths.store_path(name);
        let length = match fs::metadata(&path) {
            Ok(metadata) if metadata.is_file() => metadata.len(),
            _ => {
                return Err(StoreError::Missing {
                    name: name.to_string(),
                    expected_at: path,
                });
            }
        };
        if length == 0 {
            return Err(failed(
                "opening the store",
                &path,
                "the file is empty: no store was completed there (an interrupted creation \
                 leaves such a file); remove it and create the store again",
            ));
        }
        let (connection, meta, format) =
            sqlite::open(&path).map_err(|detail| failed("opening the store", &path, detail))?;
        Ok(Self {
            connection,
            name: name.to_string(),
            path,
            meta,
            format,
            indexed_text_bytes: 0,
        })
    }
}
