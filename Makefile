.PHONY: test check

# CPU checks of the hotiq-1214 overlay and kit (no GPU, no model files needed).
test:
	python3 hotiq-1214/tests/test_overlay.py
	python3 hotiq-1214/tests/test_config.py

# Secrets, private paths and stray artefacts.
check:
	bash hotiq-1214/tests/check_secrets.sh
