//! Exercises package directory resolution through links and aliases.
//! Uses a symbolic link or a junction on Windows.

use super::super::package_files::require_resolved;
use super::{L2dError, Path, Project, ProjectPaths, fs};

/// Makes `link` a directory link to `target`: a symbolic link, or on Windows, where
/// that needs a privilege, a junction.
fn link_dir(link: &Path, target: &Path) {
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_dir(target, link).is_ok() {
            return;
        }
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .unwrap();
        assert!(made.status.success(), "no directory link could be made");
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
}

/// The comparison of resolved paths on its own, without the check for links that
/// runs before it in `open` and `write`.
#[test]
fn a_directory_that_resolves_elsewhere_is_refused_by_the_resolved_path() {
    let project = Project::new("resolved");
    let paths = ProjectPaths::new(&project.root);
    let encoders = paths.encoders_dir();
    fs::create_dir_all(encoders.join("real-0123456789ab")).unwrap();
    require_resolved(&paths, &encoders.join("real-0123456789ab")).unwrap();

    // A link in `models/encoders/` to a directory outside it.
    let outside = project.root.join("elsewhere").join("linked-0123456789ab");
    fs::create_dir_all(&outside).unwrap();
    let link = encoders.join("linked-0123456789ab");
    link_dir(&link, &outside);
    match require_resolved(&paths, &link) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("resolves to"), "{reason}");
            assert!(reason.contains("elsewhere"), "{reason}");
            assert!(reason.contains(&encoders.display().to_string()), "{reason}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    // A link to a sibling package: the same parent, another name.
    let alias = encoders.join("alias-0123456789ab");
    link_dir(&alias, &encoders.join("real-0123456789ab"));
    match require_resolved(&paths, &alias) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("resolves to"), "{reason}")
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    // `models/` reached through a link resolves to the same place on both sides:
    // that case is the link check's, not this one's.
    let other_root = project.root.join("other-root");
    fs::create_dir_all(&other_root).unwrap();
    link_dir(&other_root.join("models"), &paths.models_dir());
    let through = ProjectPaths::new(&other_root);
    require_resolved(&through, &through.encoders_dir().join("real-0123456789ab")).unwrap();

    // Where the file system does not tell upper case from lower case, the other
    // spelling is the existing directory, and the refusal says so.
    let shouted = encoders.join("REAL-0123456789ab");
    if shouted.is_dir() {
        match require_resolved(&paths, &shouted) {
            Err(L2dError::Refused { reason }) => {
                assert!(reason.contains("`real-0123456789ab`"), "{reason}");
                assert!(reason.contains("upper case"), "{reason}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }
}
