#!/usr/bin/env python3
"""Dependency-light launcher for the evidence_value.v1 pilot builder."""
from final_warning.pillow_pyplot import install
install()
from build_evidence_value_v1_impl import main
if __name__ == "__main__":
    main()
