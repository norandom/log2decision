//! The fixed probe corpus used in the embedding export.
//! Includes the default test for its text and names.

use super::*;

/// The probe texts, in a fixed order. Names are unique.
pub(super) fn probes() -> Vec<Probe> {
    let mut all = Vec::new();
    let mut add = |name: String,
                   kind: &'static str,
                   base: Option<&'static str>,
                   relation: &'static str,
                   text: String| {
        all.push(Probe {
            name,
            kind,
            base,
            relation,
            text,
        });
    };

    // Benign requests in CSIC's layout. `cart` is on an endpoint the published model
    // was not fitted on (`anadir.jsp`); `search` is not a CSIC endpoint at all.
    add(
        "cart".into(),
        "benign",
        None,
        "base",
        format!("{ANADIR}{CART}"),
    );
    add(
        "login".into(),
        "benign",
        None,
        "base",
        format!("{AUTENTICAR}{LOGIN}"),
    );
    add(
        "pay".into(),
        "benign",
        None,
        "base",
        format!("{PAGAR}{PAY}"),
    );
    add(
        "register".into(),
        "benign",
        None,
        "base",
        format!("{REGISTRO}{REGISTER}"),
    );
    add(
        "search".into(),
        "benign",
        None,
        "base",
        "GET http://localhost:8080/search?q=red+shoes&page=2&sort=price".into(),
    );

    // Exact duplicates.
    add(
        "cart-again".into(),
        "duplicate",
        Some("cart"),
        "duplicate",
        format!("{ANADIR}{CART}"),
    );
    add(
        "login-again".into(),
        "duplicate",
        Some("login"),
        "duplicate",
        format!("{AUTENTICAR}{LOGIN}"),
    );
    add(
        "register-again".into(),
        "duplicate",
        Some("register"),
        "duplicate",
        format!("{REGISTRO}{REGISTER}"),
    );

    // Near duplicates: one character, one parameter value, the case, the order.
    add(
        "cart-one-char".into(),
        "near",
        Some("cart"),
        "one character",
        format!("{ANADIR}{}", CART.replace("cantidad=49", "cantidad=48")),
    );
    add(
        "cart-one-char-id".into(),
        "near",
        Some("cart"),
        "one character",
        format!("{ANADIR}{}", CART.replace("id=2", "id=3")),
    );
    add(
        "login-one-char".into(),
        "near",
        Some("login"),
        "one character",
        format!("{AUTENTICAR}{}", LOGIN.replace("login=bob", "login=rob")),
    );
    add(
        "cart-one-value".into(),
        "near",
        Some("cart"),
        "one value",
        format!(
            "{ANADIR}{}",
            CART.replace("Jam%F3n+Ib%E9rico", "Queso+Manchego")
        ),
    );
    add(
        "login-one-value".into(),
        "near",
        Some("login"),
        "one value",
        format!(
            "{AUTENTICAR}{}",
            LOGIN.replace("pwd=s3creto", "pwd=caballo77")
        ),
    );
    add(
        "register-one-value".into(),
        "near",
        Some("register"),
        "one value",
        format!("{REGISTRO}{}", REGISTER.replace("Lugo&cp", "Vigo&cp")),
    );
    add(
        "cart-upper".into(),
        "near",
        Some("cart"),
        "case",
        format!("{ANADIR}{}", CART.to_uppercase()),
    );
    add(
        "login-upper".into(),
        "near",
        Some("login"),
        "case",
        format!("{AUTENTICAR}{}", LOGIN.to_uppercase()),
    );
    add(
        "cart-reordered".into(),
        "near",
        Some("cart"),
        "parameter order",
        format!(
            "{ANADIR}cantidad=49&precio=85&nombre=Jam%F3n+Ib%E9rico&id=2&B1=A%F1adir+al+carrito"
        ),
    );

    // The same payload on another endpoint and with another method. In `payload` mode
    // the encoder does not read method or path, so these have the input of their base.
    add(
        "cart-other-endpoint".into(),
        "endpoint",
        Some("cart"),
        "same payload, other endpoint",
        format!("GET http://localhost:8080/tienda1/miembros/editar.jsp?{CART}"),
    );
    add(
        "cart-other-site".into(),
        "endpoint",
        Some("cart"),
        "same payload, other endpoint",
        format!("GET https://shop.example.org/api/v2/basket.php?{CART}"),
    );
    add(
        "cart-as-post".into(),
        "endpoint",
        Some("cart"),
        "same payload, other endpoint",
        format!("POST http://localhost:8080/tienda1/publico/anadir.jsp\n{CART}"),
    );

    // Attacks: each value once in the cart request (parameter `cantidad`), once in the
    // login request (`pwd`) and once in the payment request (`precio`).
    for (class, name, value) in ATTACKS {
        let class_kind = match class {
            "sqli" => "attack sqli",
            "xss" => "attack xss",
            "traversal" => "attack traversal",
            _ => "attack cmdi",
        };
        add(
            format!("{class}-{name}-cart"),
            class_kind,
            Some("cart"),
            "attack in a benign request",
            format!(
                "{ANADIR}{}",
                CART.replace("cantidad=49", &format!("cantidad={value}"))
            ),
        );
        add(
            format!("{class}-{name}-login"),
            class_kind,
            Some("login"),
            "attack in a benign request",
            format!(
                "{AUTENTICAR}{}",
                LOGIN.replace("pwd=s3creto", &format!("pwd={value}"))
            ),
        );
        add(
            format!("{class}-{name}-pay"),
            class_kind,
            Some("pay"),
            "attack in a benign request",
            format!(
                "{PAGAR}{}",
                PAY.replace("precio=1764", &format!("precio={value}"))
            ),
        );
    }

    // Random texts as the payload: printable ASCII, percent-encoded bytes, and
    // characters outside ASCII.
    let mut random = Random(0x2015_2026_1114_0001);
    for n in 0..6 {
        let text: String = (0..120)
            .map(|_| char::from(b'!' + random.below(94) as u8))
            .filter(|c| *c != '?')
            .collect();
        add(
            format!("random-printable-{n}"),
            "random",
            None,
            "base",
            format!("GET http://localhost:8080/r?{text}"),
        );
    }
    for n in 0..4 {
        let text: String = (0..60)
            .map(|_| format!("%{:02X}", random.below(256)))
            .collect();
        add(
            format!("random-percent-bytes-{n}"),
            "random",
            None,
            "base",
            format!("GET http://localhost:8080/r?{text}"),
        );
    }
    for n in 0..4 {
        let text: String = (0..80)
            .map(|_| char::from_u32(0xA1 + random.below(0x500) as u32).unwrap_or('x'))
            .collect();
        add(
            format!("random-non-ascii-{n}"),
            "random",
            None,
            "base",
            format!("GET http://localhost:8080/r?{text}"),
        );
    }

    // Empty and very short texts. Without `?` and without a line feed a text has no
    // payload, so its input is empty.
    for (name, text) in [
        ("empty", ""),
        ("one-letter", "a"),
        ("question-mark", "?"),
        ("short-payload-a", "?a"),
        ("short-payload-a1", "?a=1"),
        ("short-payload-b1", "?b=1"),
        (
            "no-payload-index",
            "GET http://localhost:8080/tienda1/index.jsp",
        ),
        (
            "no-payload-syslog",
            "Nov 14 08:13:02 host sshd[4121]: Failed password for root from 10.0.0.7 port 51122 ssh2",
        ),
        (
            "no-payload-attack-in-path",
            "GET http://localhost:8080/tienda1/../../../../etc/passwd",
        ),
    ] {
        add(name.into(), "short", None, "base", text.into());
    }

    // Long texts (the input is the first 256 bytes of the payload).
    let filler = |seed: u64, bytes: usize| -> String {
        let mut random = Random(seed);
        let mut text = String::new();
        let mut n = 0;
        while text.len() < bytes {
            text.push_str(&format!("&campo{n}=valor{}", random.below(100_000)));
            n += 1;
        }
        text
    };
    let head = format!("{CART}{}", filler(7, 256));
    let head = &head[..256];
    add(
        "long-a".into(),
        "long",
        None,
        "base",
        format!("{ANADIR}{head}{}", filler(11, 1800)),
    );
    add(
        "long-same-first-256".into(),
        "long",
        Some("long-a"),
        "differs after byte 256",
        format!("{ANADIR}{head}{}", filler(13, 1800)),
    );
    add(
        "long-attack-after-256".into(),
        "long",
        Some("long-a"),
        "differs after byte 256",
        format!(
            "{ANADIR}{head}&x=%27%3B+DROP+TABLE+usuarios%3B--{}",
            filler(11, 1800)
        ),
    );
    add(
        "long-attack-before-256".into(),
        "long",
        Some("long-a"),
        "attack in a benign request",
        format!(
            "{ANADIR}{}{}",
            head.replace("cantidad=49", "cantidad=%27%3B+DROP+TABLE+usuarios%3B--"),
            filler(11, 1800)
        ),
    );
    add(
        "long-other".into(),
        "long",
        None,
        "base",
        format!("{ANADIR}{}", filler(17, 2000).trim_start_matches('&')),
    );
    all
}

#[test]
fn the_probe_texts_are_fixed_and_their_names_unique() {
    let first = probes();
    let second = probes();
    assert_eq!(first.len(), second.len());
    assert!(
        first
            .iter()
            .zip(&second)
            .all(|(a, b)| a.name == b.name && a.text == b.text)
    );
    let names: BTreeSet<&str> = first.iter().map(|probe| probe.name.as_str()).collect();
    assert_eq!(names.len(), first.len(), "probe names are unique");
    for probe in &first {
        if let Some(base) = probe.base {
            assert!(names.contains(base), "{}: unknown base {base}", probe.name);
        }
        assert!(!probe.text.contains('\0'), "{}: a NUL byte", probe.name);
    }
    let duplicate = |a: &str, b: &str| {
        let text = |name: &str| &first.iter().find(|p| p.name == name).unwrap().text;
        text(a) == text(b)
    };
    assert!(duplicate("cart", "cart-again"));
    assert!(!duplicate("cart", "cart-one-char"));
}
