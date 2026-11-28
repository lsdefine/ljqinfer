# Decode index selection

`model/decode_source.py` dispatches through `VendorSelect` in `ops/decode/vendor_select.py` to the fused `aclnnLightningIndexer`. For batch-limit or performance work, start with this call path and `tests/test_vendor_select.py`.

The former handwritten candidate pipeline and its standalone checks are available in Git at `126fa90`; their benchmarks are not service benchmarks.
