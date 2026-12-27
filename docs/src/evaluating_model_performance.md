# Evaluating Model Performance

MLJ allows quick evaluation of a supervised model's performance against a battery of
selected losses or scores, using the [`evaluate`](@ref) or [`evaluate!`](@ref) methods.
For more on available performance measures, see [Performance
Measures](performance_measures.md).

In addition to standard resampling strategies, such as a simple hold-out and
cross-validation, the user can specify an explicit list of train/test pairs of row
indices, or define their own resampling strategies.

The third party package
[DataSplits.jl](https://davide-grheco.github.io/DataSplits.jl/stable/) also provides tools
for creating data splits, and its documentation gives examples of how to pass on those
splits to `evaluate`/`evaluate!`.

For externally logging the outcomes of performance evaluation experiments, see [Logging
Workflows](@ref)

## Evaluating against a single measure

```@setup evaluation_of_supervised_models
using MLJ
MLJ.color_off()
```

```@repl evaluation_of_supervised_models
using MLJ
X = (a=rand(12), b=rand(12), c=rand(12));
y = X.a + 2X.b + 0.05*rand(12);
model = (@load RidgeRegressor pkg=MultivariateStats verbosity=0)()
cv = CV(nfolds=3)
evaluate(model, X, y, resampling=cv, measure=l2, verbosity=0)
```

Alternatively, instead of applying `evaluate` to a model + data, one
may call `evaluate!` on an existing machine wrapping the model in
data:

```@repl evaluation_of_supervised_models
mach = machine(model, X, y)
evaluate!(mach, resampling=cv, measure=l2, verbosity=0)
```

(The latter call is a mutating call as the learned parameters stored in the
machine potentially change. )

## Multiple measures

Multiple measures are specified as a vector:

```@repl evaluation_of_supervised_models
performance_evaluation = evaluate(
    model, X, y;
    resampling=cv,
    measures=[l1, rms, rmslp1],
    verbosity=0,
)
```

[Custom measures](@ref) can also be provided.


## Multiple models

To create a short named tuple summary of a performance evaluation, one can apply the
[`describe`](@ref) method:

```@repl evaluation_of_supervised_models
describe(performance_evaluation)
```

This is useful when tabulating performance evaluations for multiple models, which you can
do by providing a vector of models in place of `model` in your `evaluate` command. The
models can also include tags to appear in the final table, as shown in the following
example:

```@repl evaluation_of_supervised_models
performance_evaluations = evaluate(
    ["const" => ConstantRegressor(), "ridge" => model], X, y;
    resampling=cv,
    measures=[l1, rms, rmslp1],
    verbosity=0,
)
table = describe.(performance_evaluations);
pretty(table)
```

One can also wrap a collection of models as a single "metamodel", which always represents
the model with the best performance evaluation estimate for the data it is trained. See
"[Comparing models of different type and nested cross-validation](@ref explicit)".


!!! info

    The [`describe`](@ref) method assumes you have at least MLJBase 1.13.0 installed.
	

## Specifying weights

Per-observation weights can be passed to measures. If a measure does not support weights,
the weights are ignored:

```@repl evaluation_of_supervised_models
holdout = Holdout(fraction_train=0.8)
weights = [1, 1, 2, 1, 1, 2, 3, 1, 1, 2, 3, 1];
evaluate!(
    mach,
    resampling=CV(nfolds=3),
    measure=[l2, rsquared],
    weights=weights,
)
```

In classification problems, use `class_weights=...` to specify a class weight dictionary.


## User-specified train/test sets

Users can either provide an explicit list of train/test pairs of row indices for resampling, as in this example:

```@repl evaluation_of_supervised_models
fold1 = 1:6; fold2 = 7:12;
evaluate!(
    mach,
    resampling = [(fold1, fold2), (fold2, fold1)],
    measures=[l1, l2],
    verbosity=0,
)
```

Or the user can define their own re-usable `ResamplingStrategy` objects; see [Custom
resampling strategies](@ref) below.


## Built-in resampling strategies

```@docs
MLJBase.Holdout
MLJBase.CV
MLJBase.StratifiedCV
MLJBase.TimeSeriesCV
MLJBase.InSample
MLJBase.TestOnly
```

## Custom resampling strategies

To define a new resampling strategy, make relevant parameters of
your strategy the fields of a new type `MyResamplingStrategy <:
MLJ.ResamplingStrategy`, and implement one of the following methods:

```julia
MLJ.train_test_pairs(my_strategy::MyResamplingStrategy, rows)
MLJ.train_test_pairs(my_strategy::MyResamplingStrategy, rows, y)
MLJ.train_test_pairs(my_strategy::MyResamplingStrategy, rows, X, y)
```

Each method takes a vector of indices `rows` and returns a
vector `[(t1, e1), (t2, e2), ... (tk, ek)]` of train/test pairs of row
indices selected from `rows`. Here `X`, `y` are the input and target
data (ignored in simple strategies, such as `Holdout` and `CV`).

Here is the code for the `Holdout` strategy as an example:

```julia
struct Holdout <: ResamplingStrategy
    fraction_train::Float64
    shuffle::Bool
    rng::Union{Int,AbstractRNG}

    function Holdout(fraction_train, shuffle, rng)
        0 < fraction_train < 1 ||
            error("`fraction_train` must be between 0 and 1.")
        return new(fraction_train, shuffle, rng)
    end
end

# Keyword Constructor
function Holdout(; fraction_train::Float64=0.7, shuffle=nothing, rng=nothing)
    if rng isa Integer
        rng = MersenneTwister(rng)
    end
    if shuffle === nothing
        shuffle = ifelse(rng===nothing, false, true)
    end
    if rng === nothing
        rng = Random.GLOBAL_RNG
    end
    return Holdout(fraction_train, shuffle, rng)
end

function train_test_pairs(holdout::Holdout, rows)
    train, test = partition(rows, holdout.fraction_train,
                          shuffle=holdout.shuffle, rng=holdout.rng)
    return [(train, test),]
end
```

## Reference

```@docs
MLJBase.evaluate!
MLJBase.evaluate
MLJBase.PerformanceEvaluation
MLJBase.CompactPerformanceEvaluation
describe
default_logger
```
