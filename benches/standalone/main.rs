#[path = "lib.rs"]
mod lib;
use lib::*;

struct Res {
    name: &'static str,
    row: &'static str,
    fields: usize,
    category: Option<Category>,
    bench: Bench,
}

fn main() {
    let jobs = experiments();
    eprintln!("running {} experiments ({N} rows each, best of 6)...", jobs.len());
    let results: Vec<Res> = jobs
        .iter()
        .map(|j| Res {
            name: j.name,
            row: j.row,
            fields: j.fields,
            category: j.category,
            bench: j.bench(N),
        })
        .collect();

    print_by_workload(&results);
    print_category_comparison(&results);
    print_overall(&results);
}

/// Display order for category blocks: `stage->commit` first (the primary
/// interest), then direct encoders, then the isolated commit stage. Each block
/// is ranked and compared only against its own category — never across.
const CATEGORY_ORDER: [Option<Category>; 3] =
    [Some(Category::StageCommit), None, Some(Category::Commit)];

/// One table per workload (row kind). Within a workload each category is its own
/// block, ranked fastest-first, with `vs best` relative to the best *in that
/// category* — two-stage measured against two-stage, direct against direct.
fn print_by_workload(results: &[Res]) {
    let mut order: Vec<&str> = Vec::new();
    for r in results {
        if !order.contains(&r.row) {
            order.push(r.row);
        }
    }
    for row in order {
        let group: Vec<&Res> = results.iter().filter(|r| r.row == row).collect();
        let fields = group[0].fields;
        eprintln!("\n=== {row}  (x{fields}) ===");
        for cat in CATEGORY_ORDER {
            let mut sub: Vec<&Res> = group.iter().copied().filter(|r| r.category == cat).collect();
            if sub.is_empty() {
                continue;
            }
            let best = sub.iter().map(|r| r.bench.ns).fold(f64::INFINITY, f64::min);
            sub.sort_by(|a, b| a.bench.ns.partial_cmp(&b.bench.ns).unwrap());

            eprintln!("\n  {}", category_label(cat));
            eprintln!(
                "  {:<16} {:>9} {:>9} {:>9}",
                "experiment", "ns/cell", "Mrow/s", "vs best"
            );
            eprintln!("  {}", "─".repeat(46));
            for r in sub {
                eprintln!(
                    "  {:<16} {:>9.3} {:>9.1} {:>9}",
                    r.name,
                    r.bench.ns,
                    r.bench.mrows,
                    format!("{:.2}x", r.bench.ns / best),
                );
            }
        }
    }
}

/// Cross-category view: per workload, the best time each category achieves and
/// the two-stage penalty (best `stage->commit` / best `direct`) — the intrinsic
/// cost of the two-phase, no-ragged-columns guarantee, isolated from which
/// dispatch mechanism won within each category.
fn print_category_comparison(results: &[Res]) {
    let mut order: Vec<&str> = Vec::new();
    for r in results {
        if r.category == Some(Category::Commit) || !workload_has_stage_commit(results, r.row) {
            continue;
        }
        if !order.contains(&r.row) {
            order.push(r.row);
        }
    }
    if order.is_empty() {
        return;
    }
    eprintln!("\n=== CATEGORY comparison (best-in-category, ns/cell) ===");
    eprintln!(
        "{:<10} {:>11} {:>11} {:>14}",
        "workload", "two-stage", "direct", "2stage/direct"
    );
    eprintln!("{}", "─".repeat(48));
    for row in order {
        let best = |cat: Option<Category>| {
            results
                .iter()
                .filter(|r| r.row == row && r.category == cat)
                .map(|r| r.bench.ns)
                .fold(f64::INFINITY, f64::min)
        };
        let two = best(Some(Category::StageCommit));
        let dir = best(None);
        eprintln!(
            "{:<10} {:>11.3} {:>11.3} {:>14}",
            row,
            two,
            dir,
            format!("{:.2}x", two / dir),
        );
    }
}

fn workload_has_stage_commit(results: &[Res], row: &str) -> bool {
    results
        .iter()
        .any(|r| r.row == row && r.category == Some(Category::StageCommit))
}

/// Cross-workload geomean ranking, computed *within* each encoding category so
/// the two families never blur together. `stage->commit` prints first (the
/// primary interest); each strategy's score is the geometric mean of its
/// per-workload slowdown vs the best of its own category in that workload.
fn print_overall(results: &[Res]) {
    for cat in [Some(Category::StageCommit), None] {
        print_overall_for(results, cat);
    }
}

fn print_overall_for(results: &[Res], cat: Option<Category>) {
    let items: Vec<&Res> = results.iter().filter(|r| r.category == cat).collect();
    if items.is_empty() {
        return;
    }

    let mut rows: Vec<&str> = Vec::new();
    for r in &items {
        if !rows.contains(&r.row) {
            rows.push(r.row);
        }
    }
    let best_of = |row: &str| {
        items
            .iter()
            .filter(|r| r.row == row)
            .map(|r| r.bench.ns)
            .fold(f64::INFINITY, f64::min)
    };
    let bests: Vec<(&str, f64)> = rows.iter().map(|&row| (row, best_of(row))).collect();

    let mut names: Vec<&str> = Vec::new();
    for r in &items {
        if !names.contains(&r.name) {
            names.push(r.name);
        }
    }

    let mut ranked: Vec<(&str, f64)> = names
        .iter()
        .map(|&name| {
            let its: Vec<&&Res> = items.iter().filter(|r| r.name == name).collect();
            let mut prod = 1.0;
            for r in &its {
                let best = bests.iter().find(|(row, _)| *row == r.row).unwrap().1;
                prod *= r.bench.ns / best;
            }
            (name, prod.powf(1.0 / its.len() as f64))
        })
        .collect();
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

    eprintln!(
        "\n=== OVERALL {} (geomean across {}) ===",
        category_label(cat),
        rows.join(", ")
    );
    eprintln!("{:<16} {:>10}", "experiment", "geomean");
    eprintln!("{}", "─".repeat(27));
    for (i, (name, geo)) in ranked.iter().enumerate() {
        let marker = if i == 0 { "   ← fastest avg" } else { "" };
        eprintln!("{:<16} {:>10}{}", name, format!("{:.2}x", geo), marker);
    }
}
