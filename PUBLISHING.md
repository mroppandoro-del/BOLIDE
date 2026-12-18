# GitHub release checklist

Use the extracted release as the repository root. The development desktop also contains old generations, private calibration files and downloaded models. Leave those outside the repository.

**Suggested repository description**

Local GGUF and SafeTensors inference, shared prompt caching, lossless model archives and optional CPU/CUDA acceleration.

**Suggested release title**

BOLIDE Generation 25 | Cross-model inference and lossless storage

**Suggested release notes**

Across four CPU models, shared-document sessions ran **1.67x faster** and follow-up answers ran **2.54x faster**. Decode throughput alone was essentially unchanged (0.997x). All 24 paired answers matched token IDs and float32 logit hashes. Across five model artifacts, the indexed archive reduced total storage by 4.71% and restored every file to its original SHA-256. Results vary by model, task and backend.

**Before publishing**

1. Include LICENSE (Apache-2.0) and preserve applicable third-party notices. Review the terms of any additional dependencies or models before distribution.
2. Keep the source archive free of weights, local profiles, DLLs and credentials. Dependencies and model links are in README.md.
3. Run the tests and report in README.md. Keep the raw results with the release. Include the model variants, hardware, workload and baseline whenever quoting speed.
4. Describe the 3B rate as a separate speed reference. Universal hardware support, guaranteed speedups, equivalence to full precision, and GPU-only 70B execution have not been demonstrated.

The archive contains a MANIFEST.sha256 inventory. Regenerate it after any edits. The experimental scripts and historical logs include failed trials. No telemetry or external model upload is required.
