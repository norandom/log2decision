//! Archives written for the tests, and the sign-in fixture.

use super::*;

/// Writes an archive with the entries `(name, lines)`.
pub fn write_archive(path: &Path, entries: &[(String, Vec<String>)]) {
    let mut writer = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    for (name, lines) in entries {
        writer
            .start_file(name.as_str(), zip::write::SimpleFileOptions::default())
            .unwrap();
        for line in lines {
            writer.write_all(line.as_bytes()).unwrap();
            writer.write_all(b"\n").unwrap();
        }
    }
    writer.finish().unwrap();
}

/// The sign-in fixture: three entries, texts repeated within and across entries, and
/// one entry the `*.log` filter leaves out.
pub fn auth_entries() -> Vec<(String, Vec<String>)> {
    let mut auth = Vec::new();
    for index in 0..240 {
        auth.push(format!("login ok user=u{:02}", index % 30));
        if index % 3 == 0 {
            auth.push(format!(
                "login failed user=u{:02} attempt={}",
                index % 30,
                index % 7
            ));
        }
        if index % 5 == 0 {
            auth.push(format!("session opened id={index}"));
        }
    }
    let mut web = Vec::new();
    for index in 0..200 {
        web.push(format!("GET /page/{} 200", index % 60));
        if index % 4 == 0 {
            web.push(format!("POST /login user=u{:02} 302", index % 30));
        }
        if index % 10 == 0 {
            // The same text as in the first entry: its first position stays there.
            web.push(format!("login ok user=u{:02}", index % 30));
        }
        if index % 9 == 0 {
            web.push(format!("challenge rejected ip=10.0.0.{}", index % 20));
        }
    }
    let notes = vec!["login notes that the entry filter leaves out".to_string()];
    vec![
        ("app/auth.log".into(), auth),
        ("app/web.log".into(), web),
        ("doc/notes.txt".into(), notes),
    ]
}
