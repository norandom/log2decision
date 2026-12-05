//! Compiling the commands of a stage: `search`, `regex`, `rex`, `head`, `tail`, `sort`,
//! `dedup` and `fields`.

use super::field::FieldRef;
use super::{
    Arg, Compiler, DEFAULT_COUNT, DEFAULT_SORT_LIMIT, Dedup, Filter, Head, Rex, Sort, SortKey,
    SortMode, Stage, args, boolean, count, options, row_field,
};
use super::{eval, field, search};

impl Compiler<'_> {
    pub(super) fn search(&self, text: &str) -> Result<Stage, String> {
        search::parse(text, &self.fields).map(|e| Stage::Filter(Filter::Search(e)))
    }

    pub(super) fn regex_stage(&mut self, text: &str) -> Result<Stage, String> {
        let list = args(text)?;
        let (field, negate, pattern) = match list.as_slice() {
            [Arg::Word(p) | Arg::Quoted(p)] => (FieldRef::Raw, false, p.clone()),
            [
                Arg::Word(f),
                op @ (Arg::Eq | Arg::Ne),
                Arg::Word(p) | Arg::Quoted(p),
            ] => (self.fields.resolve(f), *op == Arg::Ne, p.clone()),
            _ => return Err("Use regex [field=|field!=]\"<regular expression>\".".into()),
        };
        Ok(Stage::Filter(Filter::Regex {
            field,
            regex: self.regex(&pattern)?,
            negate,
        }))
    }

    pub(super) fn rex(&mut self, text: &str) -> Result<Stage, String> {
        let (positional, options) = options(
            args(text)?,
            &["field", "max_match", "mode", "offset_field"],
            "rex",
        )?;
        if options.contains_key("mode") {
            return Err(
                "rex mode=sed rewrites fields, which views of originals do not hold.".into(),
            );
        }
        if options.contains_key("offset_field") {
            return Err("rex offset_field is not supported.".into());
        }
        if let Some(n) = options.get("max_match")
            && n != "1"
        {
            return Err("rex supports max_match=1; multivalue fields are not supported.".into());
        }
        let [Arg::Word(pattern) | Arg::Quoted(pattern)] = positional.as_slice() else {
            return Err("Use rex [field=<field>] \"<regex with (?<name>...) groups>\".".into());
        };
        let name = options.get("field").map_or("_raw", String::as_str);
        let field = self.fields.resolve(name);
        if field.occurrence() {
            return Err(format!(
                "rex extracts from one original, but {name} varies by occurrence."
            ));
        }
        if !field.borrowable() {
            return Err(format!("rex reads text fields; {name} is computed."));
        }
        let regex = self.regex(pattern)?;
        let names: Vec<(usize, String)> = regex
            .capture_names()
            .enumerate()
            .filter_map(|(i, n)| n.map(|n| (i, n.to_owned())))
            .collect();
        if names.is_empty() {
            return Err("rex needs at least one named group such as (?<user>\\w+).".into());
        }
        let mut slots = Vec::with_capacity(names.len());
        for (group, name) in names {
            slots.push((group, self.fields.define(&name)?));
        }
        Ok(Stage::Rex(Rex {
            field,
            regex,
            slots,
        }))
    }

    pub(super) fn head(&mut self, text: &str) -> Result<Stage, String> {
        let trimmed = text.trim_start();
        if let Some(inner) = trimmed.strip_prefix('(') {
            let mut depth = 1;
            let mut quoted = false;
            let mut end = None;
            for (i, c) in inner.char_indices() {
                match c {
                    '"' => quoted = !quoted,
                    '(' if !quoted => depth += 1,
                    ')' if !quoted => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let end = end.ok_or("head ( is missing its closing parenthesis.")?;
            let node = eval::parse(&inner[..end], self)?;
            if node.uses_occurrence() {
                return Err("head orders originals; host and _time vary by occurrence.".into());
            }
            let (rest, options) = options(args(&inner[end + 1..])?, &["keeplast", "null"], "head")?;
            if !rest.is_empty() {
                return Err("Use head (<eval expression>) [keeplast=bool] [null=bool].".into());
            }
            return Ok(Stage::Head(Head::While {
                node,
                keeplast: options
                    .get("keeplast")
                    .map_or(Ok(false), |v| boolean(v, "keeplast"))?,
                null: options
                    .get("null")
                    .map_or(Ok(false), |v| boolean(v, "null"))?,
            }));
        }
        let (rest, options) = options(args(text)?, &["limit"], "head")?;
        let n = match (rest.as_slice(), options.get("limit")) {
            ([], None) => DEFAULT_COUNT,
            ([Arg::Word(n)], None) | ([], Some(n)) => count(n, "head")?,
            _ => return Err("Use head [<count>] or head limit=<count>.".into()),
        };
        Ok(Stage::Head(Head::Count(n)))
    }

    pub(super) fn tail(&self, text: &str) -> Result<Stage, String> {
        match args(text)?.as_slice() {
            [] => Ok(Stage::Tail(DEFAULT_COUNT)),
            [Arg::Word(n)] => Ok(Stage::Tail(count(n, "tail")?)),
            _ => Err("Use tail [<count>].".into()),
        }
    }

    fn sort_keys(&self, list: &[Arg], command: &str) -> Result<Vec<SortKey>, String> {
        let mut keys = Vec::new();
        let mut items = list.iter().peekable();
        let mut sign: Option<bool> = None;
        while let Some(item) = items.next() {
            let word = match item {
                Arg::Comma => continue,
                Arg::Word(w) => w.as_str(),
                Arg::Quoted(w) => w.as_str(),
                _ => return Err(format!("Unexpected {item:?} in {command} fields.")),
            };
            let (descending, name) = match word {
                "-" | "+" => {
                    sign = Some(word == "-");
                    continue;
                }
                w if w.len() > 1 && w.starts_with('-') => (true, &w[1..]),
                w if w.len() > 1 && w.starts_with('+') => (false, &w[1..]),
                w => (sign.unwrap_or(false), w),
            };
            sign = None;
            let mode = match name {
                "auto" => Some(SortMode::Auto),
                "str" => Some(SortMode::Str),
                "num" => Some(SortMode::Num),
                "ip" => Some(SortMode::Ip),
                _ => None,
            };
            let (mode, field_name) = match mode {
                Some(mode) if items.peek() == Some(&&Arg::Open) => {
                    items.next();
                    let Some(Arg::Word(inner) | Arg::Quoted(inner)) = items.next() else {
                        return Err(format!("{name}() needs a field name."));
                    };
                    if items.next() != Some(&Arg::Close) {
                        return Err(format!("{name}( is missing its closing parenthesis."));
                    }
                    (mode, inner.as_str())
                }
                _ => (SortMode::Auto, name),
            };
            keys.push(SortKey {
                field: row_field(&self.fields, field_name, command)?,
                mode,
                descending,
            });
        }
        Ok(keys)
    }

    pub(super) fn sort(&self, text: &str) -> Result<Sort, String> {
        let (mut rest, options) = options(args(text)?, &["limit"], "sort")?;
        let mut limit = options.get("limit").map(|n| count(n, "sort")).transpose()?;
        if let Some(Arg::Word(n)) = rest.first()
            && n.bytes().all(|b| b.is_ascii_digit())
        {
            limit = Some(count(n, "sort")?);
            rest.remove(0);
        }
        let reverse = matches!(rest.last(), Some(Arg::Word(w)) if w == "desc" || w == "d");
        if reverse {
            rest.pop();
        }
        let mut keys = self.sort_keys(&rest, "sort")?;
        if keys.is_empty() {
            return Err("sort needs at least one field, such as sort - score.".into());
        }
        if reverse {
            for key in &mut keys {
                key.descending = !key.descending;
            }
        }
        Ok(Sort {
            keys,
            limit: limit.unwrap_or(DEFAULT_SORT_LIMIT),
        })
    }

    pub(super) fn dedup(&self, text: &str) -> Result<Stage, String> {
        let mut list = args(text)?;
        let sortby = list
            .iter()
            .position(|a| *a == Arg::Word("sortby".into()))
            .map(|i| list.split_off(i));
        let (mut rest, options) =
            options(list, &["keepempty", "consecutive", "keepevents"], "dedup")?;
        if let Some(v) = options.get("keepevents")
            && boolean(v, "keepevents")?
        {
            return Err("dedup keepevents=true keeps events but clears fields, which views of originals do not hold.".into());
        }
        let mut count_value = 1;
        if let Some(Arg::Word(n)) = rest.first()
            && n.bytes().all(|b| b.is_ascii_digit())
        {
            count_value = count(n, "dedup")?;
            rest.remove(0);
        }
        let mut fields = Vec::new();
        for item in &rest {
            match item {
                Arg::Comma => {}
                Arg::Word(name) | Arg::Quoted(name) => {
                    fields.push(row_field(&self.fields, name, "dedup")?)
                }
                other => return Err(format!("Unexpected {other:?} in dedup fields.")),
            }
        }
        if fields.is_empty() {
            return Err("dedup needs at least one field.".into());
        }
        let sortby = match sortby {
            Some(clause) => {
                let keys = self.sort_keys(&clause[1..], "dedup sortby")?;
                if keys.is_empty() {
                    return Err("dedup sortby needs at least one field.".into());
                }
                Some(Sort { keys, limit: 0 })
            }
            None => None,
        };
        Ok(Stage::Dedup(Dedup {
            count: count_value.max(1),
            fields,
            keepempty: options
                .get("keepempty")
                .map_or(Ok(false), |v| boolean(v, "keepempty"))?,
            consecutive: options
                .get("consecutive")
                .map_or(Ok(false), |v| boolean(v, "consecutive"))?,
            sortby,
        }))
    }

    pub(super) fn fields_stage(&mut self, text: &str) -> Result<(), String> {
        let mut list = args(text)?;
        let mut remove = false;
        if let Some(Arg::Word(w)) = list.first_mut()
            && (w.starts_with('-') || w.starts_with('+'))
        {
            remove = w.starts_with('-');
            // "fields -a" is "fields - a".
            w.remove(0);
            if w.is_empty() {
                list.remove(0);
            }
        }
        let mut patterns = Vec::new();
        for item in list {
            match item {
                Arg::Comma => {}
                Arg::Word(name) | Arg::Quoted(name) => patterns.push(field::wildcard(&name)),
                other => return Err(format!("Unexpected {other:?} in fields.")),
            }
        }
        if patterns.is_empty() {
            return Err("fields needs at least one field name.".into());
        }
        if remove {
            self.fields.remove(patterns);
        } else {
            self.fields.keep(patterns);
        }
        Ok(())
    }
}
