//! Integration-style tests of the matching API.

use crate::*;
use std::sync::Arc;

const VPN: i64 = 1;
const TOMASZ: i64 = 2;
const KUBERNETES: i64 = 3;
const JSON: i64 = 4;
const GRAFANA: i64 = 5;
const SZYMON: i64 = 6;
const POSTGRES: i64 = 7;
const ORCA: i64 = 8;

fn index() -> PhoneticIndex {
    let mut idx = PhoneticIndex::new(Arc::new(RulesG2p::new()));
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    idx.insert(VPN, &s(&["VPN"]), &[Lang::En, Lang::Pl]);
    idx.insert(TOMASZ, &s(&["Tomasz"]), &[Lang::Pl]);
    idx.insert(KUBERNETES, &s(&["Kubernetes"]), &[]);
    idx.insert(JSON, &s(&["JSON"]), &[]);
    idx.insert(GRAFANA, &s(&["Grafana"]), &[]);
    idx.insert(SZYMON, &s(&["Szymon"]), &[Lang::Pl]);
    idx.insert(POSTGRES, &s(&["PostgreSQL"]), &[]);
    idx.insert(ORCA, &s(&["Orca"]), &[]);
    idx
}

fn dump(text: &str, spans: &[SpanMatch]) -> String {
    let mut s = format!("{text:?}:\n");
    for sp in spans {
        s.push_str(&format!("  [{}] ", sp.text));
        for c in &sp.candidates {
            s.push_str(&format!(
                "{}:{:.3} ({} {:?} vs {} {:?}{}) ",
                c.matched_form,
                c.score,
                c.span_ipa,
                c.span_lang,
                c.form_ipa,
                c.form_lang,
                if c.exact { " exact" } else { "" }
            ));
        }
        s.push('\n');
    }
    s
}

/// Assert `term` is found; if `span` is given, on exactly that span text.
fn expect(idx: &PhoneticIndex, text: &str, term: i64, span: Option<&str>) -> f32 {
    let spans = idx.find(text, &MatchOptions::default());
    let d = dump(text, &spans);
    eprintln!("{d}");
    let hit = spans.iter().find_map(|s| {
        s.candidates
            .iter()
            .find(|c| c.term_id == term)
            .map(|c| (s, c))
    });
    let (s, c) = hit.unwrap_or_else(|| panic!("term {term} not found in\n{d}"));
    if let Some(span) = span {
        assert_eq!(s.text, span, "{d}");
    }
    assert_eq!(&text[s.byte_start..s.byte_end], s.text);
    c.score
}

fn expect_none(idx: &PhoneticIndex, text: &str) {
    let spans = idx.find(text, &MatchOptions::default());
    let d = dump(text, &spans);
    eprintln!("{d}");
    assert!(spans.is_empty(), "expected no candidates:\n{d}");
}

#[test]
fn vpn_polish_letters() {
    let idx = index();
    expect(&idx, "spotkanie o wu pe en jutro", VPN, Some("wu pe en"));
    expect(&idx, "we pe en deployment", VPN, Some("we pe en"));
}

#[test]
fn vpn_misheard_acronym() {
    expect(&index(), "VBN is down", VPN, Some("VBN"));
}

#[test]
fn tomasz_as_thomas() {
    expect(&index(), "Thomas said so", TOMASZ, Some("Thomas"));
}

#[test]
fn kubernetes_split() {
    expect(&index(), "deploy na Kuber netes", KUBERNETES, Some("Kuber netes"));
}

#[test]
fn json_variants() {
    let idx = index();
    expect(&idx, "zwróć dżejson", JSON, Some("dżejson"));
    expect(&idx, "return jason", JSON, Some("jason"));
}

#[test]
fn szymon_as_simon() {
    expect(&index(), "Simon napisał", SZYMON, Some("Simon"));
}

#[test]
fn postgres_spelled() {
    let idx = index();
    let a = expect(&idx, "postgres kuel", POSTGRES, Some("postgres kuel"));
    let b = expect(&idx, "postgres q l", POSTGRES, Some("postgres q l"));
    assert!(a > 0.8 && b > 0.8, "{a} {b}");
}

#[test]
fn orca_polish_spelling() {
    expect(&index(), "orka", ORCA, Some("orka"));
}

#[test]
fn grafana() {
    expect(&index(), "otwórz grafanę", GRAFANA, Some("grafanę"));
}

#[test]
fn exact_match_flagged() {
    let idx = index();
    let spans = idx.find("sprawdź VPN i JSON", &MatchOptions::default());
    let vpn = spans.iter().find(|s| s.text == "VPN").expect("VPN span");
    assert!(vpn.candidates[0].exact && vpn.candidates[0].score == 1.0);
    assert_eq!(vpn.candidates[0].term_id, VPN);
    let json = spans.iter().find(|s| s.text == "JSON").expect("JSON span");
    assert!(json.candidates[0].exact);
    // spans sorted by position
    assert!(spans.windows(2).all(|w| w[0].byte_start <= w[1].byte_start));
}

#[test]
fn negatives() {
    let idx = index();
    expect_none(&idx, "ten tekst jest zupełnie zwyczajny i nie ma nazw");
    expect_none(&idx, "the quick brown fox");
}

#[test]
fn more_negatives() {
    let idx = index();
    for t in [
        "jutro rano idę do pracy i potem na zakupy",
        "we need to ship this by friday",
        "dobrze, to zrobimy to jutro po południu",
        "can you send me the report",
    ] {
        let spans = idx.find(t, &MatchOptions::default());
        eprintln!("{}", dump(t, &spans));
        assert!(spans.len() <= 1, "{}", dump(t, &spans));
    }
}

#[test]
fn remove_and_len() {
    let mut idx = index();
    assert_eq!(idx.len(), 8);
    idx.remove(ORCA);
    assert_eq!(idx.len(), 7);
    let spans = idx.find("orka", &MatchOptions::default());
    assert!(spans.iter().all(|s| s.candidates.iter().all(|c| c.term_id != ORCA)));
    // re-insert replaces
    idx.insert(TOMASZ, &["Tomasz".into(), "Tomash".into()], &[Lang::Pl]);
    assert_eq!(idx.len(), 7);
}

#[test]
fn sounds_like_variants_are_used() {
    let mut idx = index();
    idx.insert(
        VPN,
        &["VPN".into(), "wu pe en".into(), "VBN".into()],
        &[Lang::En, Lang::Pl],
    );
    let spans = idx.find("mamy problem z wu pe en", &MatchOptions::default());
    let s = spans.iter().find(|s| s.text == "wu pe en").unwrap();
    assert!(s.candidates[0].exact);
    assert_eq!(s.candidates[0].matched_form, "wu pe en");
}

#[test]
fn search_api() {
    let idx = index();
    let hits = idx.search("kubernetis", 3);
    assert_eq!(hits[0].term_id, KUBERNETES, "{hits:?}");
    let hits = idx.search("wu pe en", 3);
    assert_eq!(hits[0].term_id, VPN, "{hits:?}");
    let hits = idx.search("Orca", 3);
    assert_eq!(hits[0].score, 1.0);
}

#[test]
fn window_match_and_phrase_readings() {
    let g = RulesG2p::new();
    let (score, range) =
        best_window_match(&g, "Kubernetes", "wczoraj na kuber netes padło").unwrap();
    assert!(score > 0.75, "{score}");
    assert_eq!(&"wczoraj na kuber netes padło"[range], "kuber netes");
    let r = phrase_readings(&g, "wu pe en", &[Lang::Pl]);
    assert_eq!(r[0].phones.to_string(), "vupɛɛn");
    let r = phrase_readings(&g, "VPN", &[]);
    assert!(r.iter().any(|r| r.lang == Lang::En && r.phones.to_string() == "vipiɛn"));
    assert!(r.iter().any(|r| r.lang == Lang::Pl && r.phones.to_string() == "fawpɛɛn"));
}

#[test]
fn serde_output() {
    // Compile-time check that the result types implement Serialize.
    fn is_ser<T: serde::Serialize>(_: &T) {}
    let idx = index();
    let spans = idx.find("Thomas", &MatchOptions::default());
    is_ser(&spans);
    is_ser(&Lang::Pl);
}

/// Benchmark: `cargo test --release -- --ignored bench_find --nocapture`
#[test]
#[ignore]
fn bench_find() {
    let syll = [
        "ka", "ro", "mi", "sta", "pel", "dor", "an", "ve", "li", "zu", "gra", "fo", "ten", "bar",
        "ni", "qu", "shi", "tre", "mon", "ex",
    ];
    let mut idx = PhoneticIndex::new(Arc::new(RulesG2p::new()));
    let mut seed: u64 = 12345;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize
    };
    for id in 0..2000 {
        let n = 2 + rnd() % 3;
        let mut w: String = (0..n).map(|_| syll[rnd() % syll.len()]).collect();
        if id % 10 == 0 {
            w = w.to_uppercase().chars().take(3 + rnd() % 2).collect();
        }
        let mut c = w.chars();
        let w: String = c.next().unwrap().to_uppercase().chain(c).collect();
        idx.insert(id, &[w.clone(), format!("{w} {}", syll[rnd() % 20])], &[]);
    }
    let text = "no więc wczoraj na spotkaniu Tomasz powiedział że deploy na kubernetes \
        się wywalił bo ktoś zmienił konfigurację w grafanie i trzeba będzie to naprawić \
        jutro rano zanim klient zauważy że dashboard VPN nie działa a potem idziemy na \
        lunch i omawiamy plan na kolejny sprint z całym zespołem oraz z Szymonem";
    assert!(text.split_whitespace().count() >= 50);
    let opts = MatchOptions::default();
    let _ = idx.find(text, &opts); // warm caches
    let t = std::time::Instant::now();
    let n = 20;
    let mut spans = 0;
    for _ in 0..n {
        idx = {
            // the token cache is not cleared: this measures the warm path
            idx
        };
        spans = idx.find(text, &opts).len();
    }
    let per = t.elapsed() / n;
    eprintln!("find: {per:?} per call, {spans} spans, 2000 terms");
}

#[test]
#[ignore]
fn explore_margins() {
    let mut idx = index();
    let extra = ["Tomek", "Kasia", "Ania", "Piotr", "Docker", "Slack", "GitHub", "Jira", "Terraform", "AWS", "API", "Rust", "Python", "React", "Ola", "Bartek", "Wojtek", "Gdańsk", "Kraków", "k8s", "S3", "OAuth", "Redis", "Kafka", "Linux", "niri", "Haiku", "Opus", "Claude", "Anthropic"];
    for (i, t) in extra.iter().enumerate() {
        idx.insert(100 + i as i64, &[t.to_string()], &[]);
    }
    let opts = MatchOptions { threshold: 0.72, ..Default::default() };
    for t in [
        "ten tekst jest zupełnie zwyczajny i nie ma nazw",
        "the quick brown fox",
        "jutro rano idę do pracy i potem na zakupy",
        "we need to ship this by friday",
        "dobrze, to zrobimy to jutro po południu",
        "can you send me the report",
        "a to jest tak że on mi powiedział że nie przyjdzie bo ma dużo roboty",
        "please push the changes to the repo and open a pull request",
        "zapisz plik w katalogu domowym i uruchom ponownie komputer",
        "wrzuć to na gita i zrób pull request do mastera",
        "postaw to na dokerze i daj znać na slaku",
        "pajton ma problem z redisem",
        "terraform apply na a wu es",
        "zapytaj klauda albo opusa",
    ] {
        let spans = idx.find(t, &opts);
        eprintln!("{}", dump(t, &spans));
    }
}
