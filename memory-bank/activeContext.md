# Active Context

## Current State
CoreML conversion completed and pushed to GitHub. Memory bank initialized.

## Recent Changes (2026-01-25)
1. **Created convert_to_coreml.py**: Complete conversion pipeline handling mixed precision + LeakyReLU issues
2. **Generated rotnet_custom_resnet50.mlpackage**: 131.3 MB CoreML model for iOS 15+
3. **Created RotNetSwiftExample.swift**: iOS integration example with tanh→degrees conversion
4. **Initialized memory-bank/**: Project documentation (6 core files)
5. **Added .cursor/rules/**: CoreML conversion patterns for future reference
6. **Committed and pushed**: `6f0860f Add CoreML conversion with mixed precision fix`
7. **Installed git-lfs**: Required for pushing large model files

## Key Decisions Made
1. **Replace LeakyReLU with ReLU**: Required for coremltools 9.0 compatibility with TF 2.16
2. **Use float32 precision**: Mixed precision (fp16) causes dtype mismatches in LeakyReLU
3. **Rebuild model architecture**: Exact layer names for weight transfer, ReLU instead of LeakyReLU
4. **Use tanh output**: Model outputs tanh (-1 to 1), convert with `(x+1)*180` for 0-360°
5. **Use uv for Python env**: Faster package management than pip

## Files in Repository
- `convert_to_coreml.py` - Working CoreML conversion script
- `RotNetSwiftExample.swift` - Swift/iOS integration example
- `memory-bank/` - Project documentation
- `.cursor/rules/` - Cursor AI rules including coreml-conversion.mdc

## Next Steps
- Test CoreML model with real rotated images (not random noise)
- Integrate into iOS app and benchmark inference speed
- Consider iOS 13 compatibility (neuralnetwork format) if needed
- Consider retraining with ReLU if accuracy difference is significant
