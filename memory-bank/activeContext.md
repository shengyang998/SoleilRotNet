# Active Context

## Current State
CoreML conversion completed successfully.

## Recent Changes (2026-01-25)
1. **Created convert_to_coreml.py**: Complete conversion pipeline
2. **Generated rotnet_custom_resnet50.mlpackage**: 131.3 MB CoreML model
3. **Created RotNetSwiftExample.swift**: iOS integration example

## Key Decisions Made
1. **Replace LeakyReLU with ReLU**: Required for coremltools compatibility
2. **Use float32 precision**: Mixed precision causes dtype mismatches
3. **Rebuild model architecture**: Transfer weights by matching layer names
4. **Use tanh output**: Original model uses tanh (-1 to 1), not sigmoid

## Files Modified
- `convert_to_coreml.py` - Complete rewrite with proper architecture matching
- `.venv/` - Recreated with uv for proper package management

## Next Steps
- Test CoreML model with real images (not random noise)
- Integrate into iOS app
- Consider retraining with ReLU if accuracy difference is significant
