# Makefile for verb-gloss-wsd

UV=uv
FIND=find

help:    ## Show this help
	@grep -h "##" $(MAKEFILE_LIST) | grep -v grep | sed -e "s/\$$//" -e "s/##//"

install: ## Install dependencies and set up environment
	@echo "Installing dependencies"
	@$(UV) sync

	@echo "Upgrading pip"
	@$(UV) run python -m ensurepip --upgrade

	@echo "Downloading spaCy language model"
	@$(UV) run python -m spacy download en_core_web_sm

	@echo "Downloading SentenceTransformer model"
	@$(UV) run python -c "from sentence_transformers import SentenceTransformer; import os; cache_folder = os.path.expanduser('~/.cache/huggingface/sentence_transformers'); os.makedirs(cache_folder, exist_ok=True); SentenceTransformer('all-mpnet-base-v2', cache_folder=cache_folder)"

show:   ## Show installed packages
	$(UV) pip list

clean:  ## Clean temporary and cache files
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov
	$(FIND) . -type f -name '*~' -delete
	$(FIND) . -type f -name '*.pyc' -delete
	$(FIND) . -type d -name '__pycache__' -delete

wipe:   ## Delete all uv-related files for a fresh start
wipe: clean
	@echo "Removing uv.lock"
	rm -f uv.lock

run:    ## Run the analysis application (default)
	$(UV) run python -m VerbGlossWSD.main analyse --display

fetch:  ## Fetch data
	$(UV) run python -m VerbGlossWSD.main fetch

analyse: ## Run verb gloss WSD analysis
	$(UV) run python -m VerbGlossWSD.main analyse

evaluate: ## Compare analysis results with golden standard
	$(UV) run python -m VerbGlossWSD.main evaluate

smoke:  ## Run a quick smoke on each src file
	$(UV) run python -m VerbGlossWSD.VerbClause

test:   ## Run all tests
	@echo "Running VerbClause generation tests..."
	$(UV) run python tests/test_verb_clauses_generation.py
# 	@echo "Running targeted SVO extraction tests..."
# 	$(UV) run python tests/test_targeted_svo_extraction.py

test-verbose: ## Run tests with detailed output
	@echo "Running VerbClause generation tests with verbose output..."
	$(UV) run python tests/test_verb_clauses_generation.py
	@echo "Running targeted SVO extraction tests with verbose output..."
	$(UV) run python tests/test_targeted_svo_extraction.py

test-svo: ## Run SVO extraction tests only
	$(UV) run python tests/test_targeted_svo_extraction.py

test-clause: ## Run VerbClause generation tests only  
	$(UV) run python tests/test_verb_clauses_generation.py

test-quick: ## Run a quick test (SVO extraction only)
	$(UV) run python tests/test_targeted_svo_extraction.py

test-frame: ## Run frame template conversion tests only (if available)
	@echo "Frame template tests not yet implemented"