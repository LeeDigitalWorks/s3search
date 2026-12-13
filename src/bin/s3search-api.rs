#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() {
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
}
