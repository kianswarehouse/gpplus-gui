"""Kernel Flows texts and defaults, kept apart from ``kflow.py`` so the page can show them without importing
torch / gpytorch at start-up (``kflow`` re-exports them)."""

DEFAULTS = {"k": 5, "fraction": 0.5, "seed": 0}

# Shown with the kernel flow parts of the GUI. The ρ formula matches Owhadi & Yoo (2019) (checked against
# ||u - v||²/||u||² from the two interpolants); how it is used differs, and the losses are not yet checked.
VARIANT_NOTE = ("Kernel Flows variant: ρ on fixed random halves of the training data, prior kernel without noise "
                "(Owhadi & Yoo, 2019, draw new random batches at every step).")
EXPERIMENTAL_NOTE = "* Experimental: this may not be working correctly in the current build."
