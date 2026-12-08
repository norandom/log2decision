//! The HTTP CSIC 2010 adapter (requirements 1.2, 9.7, 10.4): text layout, labels, group
//! keys, routing/payload separation and dataset location.
//!
//! The excerpt below is committed with the tests. The real dataset is untracked; the
//! real-file test is skipped with a printed note when it is absent.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use l2d_core::adapters::csic2010::{
    CSIC2010_FILE_NAME, Csic2010Adapter, Csic2010Counts, group_key, split_routing,
};
use l2d_core::{InputAdapter, InputSummary, L2dError, Label, LogRecord, LogsFrame, ProjectPaths};

mod dataset;
mod layout;
mod rows;

const HEADER: &str = ",Method,User-Agent,Pragma,Cache-Control,Accept,Accept-encoding,Accept-charset,language,host,cookie,content-type,connection,lenght,content,classification,URL";

/// The request-header columns between `Method` and `cookie`, as in the dataset. The
/// quoted fields with commas are what makes every data row need a real CSV reader.
const AGENT: &str = r#"Mozilla/5.0 (compatible; Konqueror/3.5; Linux) KHTML/3.5.8 (like Gecko),no-cache,no-cache,"text/xml,application/xml,application/xhtml+xml,text/html;q=0.9,text/plain;q=0.8,image/png,*/*;q=0.5","x-gzip, x-deflate, gzip, deflate","utf-8, utf-8;q=0.5, *;q=0.5",en,localhost:8080"#;

const SQL_BODY: &str = "id=2&nombre=Jam%F3n+Ib%E9rico&precio=85&cantidad=%27%3B+DROP+TABLE+usuarios%3B+SELECT+*+FROM+datos+WHERE+nombre+LIKE+%27%25&B1=A%F1adir+al+carrito";

fn get(status: &str, class: &str, cookie: &str, url_field: &str) -> String {
    format!("{status},GET,{AGENT},JSESSIONID={cookie},,close,,,{class},{url_field}")
}

fn with_body(status: &str, method: &str, class: &str, body: &str, url_field: &str) -> String {
    format!(
        "{status},{method},{AGENT},JSESSIONID=B0,application/x-www-form-urlencoded,Connection: close,Content-Length: {},{body},{class},{url_field}",
        body.len()
    )
}

/// Ten data rows in the layout of `csic_database.csv`.
fn excerpt() -> String {
    let rows = [
        // 1: plain GET.
        get(
            "Normal",
            "0",
            "A1",
            "http://localhost:8080/tienda1/index.jsp HTTP/1.1",
        ),
        // 2: GET with a query string.
        get(
            "Normal",
            "0",
            "A2",
            "http://localhost:8080/tienda1/publico/anadir.jsp?id=3&nombre=Vino+Rioja&precio=100&cantidad=55&B1=A%F1adir+al+carrito HTTP/1.1",
        ),
        // 3: POST with a body.
        with_body(
            "Normal",
            "POST",
            "0",
            "id=3&nombre=Vino+Rioja&precio=100&cantidad=55&B1=A%F1adir+al+carrito",
            "http://localhost:8080/tienda1/publico/anadir.jsp HTTP/1.1",
        ),
        // 4: POST with an attack in the body.
        with_body(
            "Anomalous",
            "POST",
            "1",
            SQL_BODY,
            "http://localhost:8080/tienda1/publico/anadir.jsp HTTP/1.1",
        ),
        // 5: attack with raw quotes, commas and spaces in the query string.
        get(
            "Anomalous",
            "1",
            "A5",
            r#""http://localhost:8080/tienda1/publico/pagar.jsp?modo=insertar&precio=183','0','0');waitfor delay ""0:0:15"";--&B1=Pasar+por+caja HTTP/1.1""#,
        ),
        // 6: the request of row 1 again with another session cookie.
        get(
            "Normal",
            "0",
            "A6",
            "http://localhost:8080/tienda1/index.jsp HTTP/1.1",
        ),
        // 7: PUT with a body on a path that only attacks use.
        with_body(
            "Anomalous",
            "PUT",
            "1",
            "modo=entrar&login=bob",
            "http://localhost:8080/tienda1/publico/entrar.jsp.BAK HTTP/1.1",
        ),
        // 8: the two label columns disagree.
        get(
            "Normal",
            "1",
            "A8",
            "http://localhost:8080/tienda1/miembros/salir.jsp HTTP/1.1",
        ),
        // 9: too few fields.
        "Anomalous,GET,only-three-fields".to_string(),
        // 10: the endpoint of row 2 with an attack in the query string.
        get(
            "Anomalous",
            "1",
            "A10",
            "http://localhost:8080/tienda1/publico/anadir.jsp?id=2&nombre=%3CSCRIPT%3Ealert%28%22Paros%22%29%3B%3C%2FSCRIPT%3E&precio=85 HTTP/1.1",
        ),
    ];
    format!("{HEADER}\n{}\n", rows.join("\n"))
}

/// A scratch directory in the system temp folder, removed when dropped.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("l2d-core-csic2010-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn file(&self, name: &str, content: &str) -> PathBuf {
        let path = self.dir.join(name);
        std::fs::write(&path, content).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn read_counted(name: &str, content: &str) -> (Vec<LogRecord>, InputSummary, Csic2010Counts) {
    let scratch = Scratch::new(name);
    let path = scratch.file(CSIC2010_FILE_NAME, content);
    let (logs, summary, counts) = Csic2010Adapter::new().read_counted(&path).unwrap();
    assert_eq!(*logs.frame().schema().as_ref(), LogsFrame::schema());
    assert_eq!(logs.frame().column("group").unwrap().null_count(), 0);
    (logs.to_records(), summary, counts)
}

/// Design postconditions: every text is unique; `records` = occurrences + skipped.
fn assert_postconditions(records: &[LogRecord], summary: &InputSummary) {
    let texts: HashSet<&str> = records.iter().map(|r| r.text.as_str()).collect();
    assert_eq!(texts.len(), records.len(), "every returned text is unique");
    assert_eq!(summary.distinct_texts, records.len() as u64);
    let occurrences: u64 = records.iter().map(|r| u64::from(r.occurrences)).sum();
    assert_eq!(summary.records, occurrences + summary.skipped.len() as u64);
}
