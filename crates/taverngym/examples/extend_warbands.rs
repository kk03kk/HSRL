use std::{fs::File, io::BufWriter, path::Path};
use taverngym::warband::{Bank, offline};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [source, target, receipt, workers] = args.as_slice() else {
        return Err("usage: extend_warbands SOURCE TARGET RECEIPT WORKERS".into());
    };
    let bank = Bank::open(Path::new(source))?;
    let workers = workers.parse().map_err(|_| "invalid worker count")?;
    let writer = |path| {
        File::create_new(path)
            .map(BufWriter::new)
            .map_err(|e| e.to_string())
    };
    offline::build(bank, workers, writer(target)?, writer(receipt)?)
}
