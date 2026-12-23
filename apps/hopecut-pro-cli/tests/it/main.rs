mod cli;
mod workflows;

fn hopecut_pro_command() -> std::process::Command {
    let executable = std::env::var_os("NEXTEST_BIN_EXE_hopecut_pro_cli").unwrap_or_else(|| env!("CARGO_BIN_EXE_hopecut-pro-cli").into());
    std::process::Command::new(executable)
}

#[test]
fn cli_executable_is_resolved() {
    assert!(std::path::Path::new(hopecut_pro_command().get_program()).is_file());
}
