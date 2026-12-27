# Code Organization

![](material/MLJ_stack.svg)

*Dependency chart for MLJ repositories. Repositories with dashed
connections do not currently exist but are planned/proposed.*

## Functionality Map

Use the table below to locate where each part of MLJ's functionality lives:

| Functionality | Repository / Location |
| :--- | :--- |
| User entry point, re-exports, and manual | [MLJ.jl](https://github.com/JuliaAI/MLJ.jl) (`src/MLJ.jl`, `docs/src/`) |
| Model interface (`fit`, `predict`, `transform`) | [MLJModelInterface.jl](https://github.com/JuliaAI/MLJModelInterface.jl) |
| Machines, `evaluate!`, resampling, pipelines, model stacking, learning networks | [MLJBase.jl](https://github.com/JuliaAI/MLJBase.jl) |
| Model registry, `@load`, `models()`, `matching()` | [MLJModels.jl](https://github.com/JuliaAI/MLJModels.jl) |
| Performance measures (losses, scores, ROC, confusion matrices) | [StatisticalMeasures.jl](https://github.com/JuliaAI/StatisticalMeasures.jl) |
| Scientific types (`Continuous`, `OrderedFactor`, `Multiclass`, `Count`, etc; `Table`, `scitype`, `coerce`) | [ScientificTypesBase.jl](https://github.com/JuliaAI/ScientificTypesBase.jl), [ScientificTypes.jl](https://github.com/JuliaAI/ScientificTypes.jl) |
| Model and measure traits (stubs) | [StatisticalTraits.jl](https://github.com/JuliaAI/StatisticalTraits.jl) |
| Data preprocessing and encoding transformers | [MLJTransforms.jl](https://github.com/JuliaAI/MLJTransforms.jl) |
| Hyperparameter tuning (`TunedModel`) | [MLJTuning.jl](https://github.com/JuliaAI/MLJTuning.jl) |
| Homogeneous ensembles (`EnsembleModel`) | [MLJEnsembles.jl](https://github.com/JuliaAI/MLJEnsembles.jl) |
| Iterative model control (`IteratedModel`) | [MLJIteration.jl](https://github.com/JuliaAI/MLJIteration.jl) |
| Oversampling/undersampling (`BalancedModel`) | [MLJBalancing.jl](https://github.com/JuliaAI/MLJBalancing.jl) |
| Feature selection (`RecursiveFeatureSelection`) | [FeatureSelection.jl](https://github.com/JuliaAI/FeatureSelection.jl) |
| Lightweight wrappers (`Transformer`, `BinaryThresholdPredictor`) | [MLJWrappers.jl](https://github.com/JuliaAI/MLJWrappers.jl) |
| Model interface tests & ecosystem integration tests | [MLJTestInterface.jl](https://github.com/JuliaAI/MLJTestInterface.jl), [MLJTestIntegration.jl](https://github.com/JuliaAI/MLJTestIntegration.jl) |
| OpenML dataset integration & MLflow tracking | [OpenML.jl](https://github.com/JuliaAI/OpenML.jl), [MLJFlow.jl](https://github.com/JuliaAI/MLJFlow.jl) |

## Detailed Ecosystem Overview

For a detailed description of each package in the MLJ ecosystem, see the [MLJ Ecosystem page](https://juliaml.ai/ecosystem).
