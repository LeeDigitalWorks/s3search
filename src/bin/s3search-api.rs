#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    s3search::object_runtime::configure_process_memory_policy();
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if let Some(outcome) = s3search::object_runtime::try_validate_config_args(&args) {
        match outcome {
            Ok(summary) => {
                println!("{summary}");
                return;
            }
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
    }
    let worker_threads = match s3search::object_runtime::resolve_worker_threads() {
        Ok(threads) => threads,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    let mut builder = tokio::runtime::Builder::new_multi_thread();
    builder.enable_all();
    if let Some(threads) = worker_threads {
        builder.worker_threads(threads);
    }
    let rt = match builder.build() {
        Ok(rt) => rt,
        Err(error) => {
            eprintln!("failed to build tokio runtime: {error}");
            std::process::exit(1);
        }
    };
    rt.block_on(async {
        if let Some(outcome) = s3search::object_runtime::try_run_builder_args(&args).await {
            match outcome {
                Ok(summary) => {
                    println!("{summary}");
                    return;
                }
                Err(error) => {
                    eprintln!("{error}");
                    std::process::exit(1);
                }
            }
        }
        if let Err(error) = s3search::object_runtime::run_api_with_args(&args).await {
            eprintln!("{error}");
            std::process::exit(1);
        }
    });
}
