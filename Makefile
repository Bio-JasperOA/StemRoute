.PHONY: install install-rust test test-rust demo demo-rust clean

install:
	pip install -e .

install-rust:
	cargo build --release --manifest-path rust/stemroute-rs/Cargo.toml

test:
	pytest -v tests/test_stemroute.py

test-rust:
	cargo test --manifest-path rust/stemroute-rs/Cargo.toml

demo:
	stemroute quick-mode --workdir stemroute_work --project-name demo_run --demo

demo-rust:
	./rust/stemroute-rs/target/release/stemroute-rs demo --workdir stemroute_rs_work --project-name demo_run

clean:
	rm -rf stemroute_work stemroute_rs_work build dist *.egg-info .pytest_cache rust/stemroute-rs/target
