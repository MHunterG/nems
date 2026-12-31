.PHONY: lean lean-full lean-check lean-sync lean-upstream

# Check declarations in Lean and audit the emitted axiom dependencies.
lean:
	./formal/check.sh --kernel

# Also replay the dependency closure in the independent Nanoda checker.
lean-full:
	./formal/check.sh

# No compiler, downloads or nonstandard Python packages needed.
lean-check:
	python3 formal/audit.py

# Explicitly refresh the committed certificates after editing the constructions.
lean-sync:
	python3 formal/audit.py --write

# Optional networked comparison with the pinned VA00 sources.
lean-upstream:
	python3 formal/prepare.py
