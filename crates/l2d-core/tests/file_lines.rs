//! The workspace keeps every source and test file at 400 lines or fewer (owner decision
//! of 27 November 2026). This check walks the Rust files under `crates/` and the Python
//! files under `tools/`. Files that were longer when the limit was set are listed in
//! `file_lines_allow.txt` with their length at that time. A listed file may shrink but not
//! grow, and it must leave the list once it is split. The list only ever gets shorter.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const LIMIT: usize = 400;

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the workspace root resolves")
}

fn skipped(name: &str) -> bool {
    name.starts_with('.') || matches!(name, "target" | "__pycache__" | "node_modules")
}

fn walk(dir: &Path, extension: &str, found: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if !skipped(&name) {
                walk(&path, extension, found);
            }
        } else if path.extension().is_some_and(|e| e == extension) {
            found.push(path);
        }
    }
}

fn lengths(root: &Path) -> BTreeMap<String, usize> {
    let mut files = Vec::new();
    walk(&root.join("crates"), "rs", &mut files);
    walk(&root.join("tools"), "py", &mut files);
    files
        .into_iter()
        .map(|path| {
            let text = fs::read_to_string(&path).expect("a source file reads as UTF-8");
            let relative = path
                .strip_prefix(root)
                .expect("under the workspace")
                .to_string_lossy()
                .replace('\\', "/");
            (relative, text.lines().count())
        })
        .collect()
}

fn allowed() -> BTreeMap<String, usize> {
    include_str!("file_lines_allow.txt")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let (path, lines) = line
                .rsplit_once(char::is_whitespace)
                .expect("an entry is `path lines`");
            let lines = lines.parse().expect("an entry's length is a number");
            (path.trim().to_string(), lines)
        })
        .collect()
}

#[test]
fn every_source_and_test_file_stays_within_the_line_limit() {
    let root = workspace();
    let lengths = lengths(&root);
    let allowed = allowed();
    let mut problems = Vec::new();
    for (path, &lines) in &lengths {
        match allowed.get(path) {
            None if lines > LIMIT => problems.push(format!(
                "{path} has {lines} lines, over the limit of {LIMIT}: split it by responsibility"
            )),
            Some(&listed) if lines > listed => problems.push(format!(
                "{path} has {lines} lines, more than the {listed} it had when the limit was set: \
                 split it rather than grow it"
            )),
            Some(_) if lines <= LIMIT => problems.push(format!(
                "{path} has {lines} lines, within the limit: remove it from file_lines_allow.txt"
            )),
            _ => {}
        }
    }
    for path in allowed.keys() {
        if !lengths.contains_key(path) {
            problems.push(format!(
                "{path} is listed in file_lines_allow.txt but no longer exists: remove it"
            ));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
