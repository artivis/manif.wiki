## Ceres

While the **manif** package computes Jacobians by differentiating with respect to a
local perturbation on the tangent space, many non-linear solvers
(including [Ceres](http://ceres-solver.org/)) expect them to be differentiated
with respect to the underlying representation vector of the group element
(e.g. wrt the quaternion parameters vector
for <img src="https://latex.codecogs.com/svg.latex?SO(3)"/>).

Considering,  

<img src="https://latex.codecogs.com/svg.latex?\bf&space;x"/>: a group element (e.g. of SO(3)),  
<img src="https://latex.codecogs.com/svg.latex?\delta\bf&space;x"/>: the error vector, defined tangent to the group at <img src="https://latex.codecogs.com/svg.latex?\bf&space;x"/>,  
<img src="https://latex.codecogs.com/svg.latex?{\bf&space;e}=f({\bf&space;x+\delta\bf&space;x})"/>: an error function,

one is interested in linearizing the error function,

<p align="center"><img src="https://latex.codecogs.com/svg.latex?f({\bf&space;x\oplus\delta\bf&space;x})\approx{\bf&space;e}+{\bf&space;J}_{\delta\bf&space;x}^{e}~\delta\bf&space;x&space;."/></a></center>&nbsp;

Therefore we have to compute the Jacobian

<p align="center"><img src="https://latex.codecogs.com/svg.latex?{\bf&space;J}_{\delta\bf&space;x}^{e}=\frac{\partial{\bf&space;e}}{\partial{\bf&space;x}}=\frac{\partial&space;f({\bf&space;x})}{\partial{\bf&space;x}}=\lim_{\delta\bf&space;x\to0}\frac{f({\bf&space;x}\oplus\delta\bf&space;x)\ominus&space;f({\bf&space;x})}{\delta\bf&space;x},&space;(1)"/></a></center>&nbsp;

that is, **the Jacobian of <img src="https://latex.codecogs.com/svg.latex?f({\bf&space;x})"/>
with respect to a perturbation on the tangent space**.
With this, the
state update is computed on the manifold's tangent space.

In the Ceres framework, the computation of this Jacobian is decoupled
in two folds as explained hereafter.  
The following terminology should sound familiar to Ceres users.

Ceres [`CostFunction`](http://ceres-solver.org/nnls_modeling.html#costfunction)
is the class representing and implementing a function
<img src="https://latex.codecogs.com/svg.latex?{\bf&space;e}=f({\bf&space;x})"/>, e.g.

```cpp
class QuadraticCostFunction : public ceres::SizedCostFunction<1, 1> {
 public:
  virtual ~QuadraticCostFunction() {}
  virtual bool Evaluate(double const* const* parameters,
                        double* residuals,
                        double** jacobians) const {
    const double x = parameters[0][0];
    residuals[0] = 10 - x;

    // Compute the Jacobian if asked for.
    if (jacobians != NULL && jacobians[0] != NULL) {
      jacobians[0][0] = -1;
    }
    return true;
  }
};
```

It produces the Jacobian,

<p align="center"><img src="https://latex.codecogs.com/svg.latex?{\bf&space;J}_{{\bf&space;x}\oplus\delta\bf&space;x}^{e}=\frac{\partial{\bf&space;e}}{\partial({\bf&space;x}\oplus\delta\bf&space;x)}=\lim_{\mathbf&space;h\to0}\frac{&space;f({\bf&space;x}+\mathbf&space;h)-f({\bf&space;x})}{\mathbf&space;h}.&space;(2)"/></a></center>&nbsp;

In Ceres, a [`LocalParameterization`](http://ceres-solver.org/nnls_modeling.html#localparameterization) can be associated to a state.

```cpp
Eigen::Quaterniond my_state;

ceres::Problem::Options problem_options;
ceres::Problem problem(problem_options);

// Add the state to Ceres problem
problem->AddParameterBlock(my_state.data(), 4);

// Associate a LocalParameterization to the state vector
problem_->SetParameterization(my_state.data(),
                              new EigenQuaternionParameterization() );
```

The `LocalParameterization` class (and derived) performs the state update step
of the optimization - the
<img src="https://latex.codecogs.com/svg.latex?{\bf&space;x}\oplus\delta\bf&space;x"/>
operation. While the function operates for any <img src="https://latex.codecogs.com/svg.latex?\mathbf\delta\bf&space;x"/>, its Jacobian is evaluated for
<img src="https://latex.codecogs.com/svg.latex?\delta\bf&space;x=0"/>
thus providing the Jacobian,

<p align="center"><img src="https://latex.codecogs.com/svg.latex?{\bf&space;J}_{\delta\bf&space;x}^{{\bf&space;x}\oplus\delta\bf&space;x}=\frac{\partial({\bf&space;x}\oplus\delta\bf&space;x)}{\partial\delta\bf&space;x}=\lim_{\delta\bf&space;x\to0}\frac{{\bf&space;x}\oplus(\delta\bf&space;x+\delta\bf&space;x)-{\bf&space;x}\oplus\mathbf\delta\bf&space;x}{\delta\bf&space;x}=\lim_{\delta\bf&space;x\to0}\frac{{\bf&space;x}\oplus\delta\bf&space;x-{\bf&space;x}}{\delta\bf&space;x}.&space;(3)"/></a></center>&nbsp;

Once both the `CostFunction` and `LocalParameterization`'s Jacobians are evaluated,
`Ceres` internally computes `(1)` with the following product,

<p align="center"><img src="https://latex.codecogs.com/svg.latex?{\bf&space;J}_{\delta\bf&space;x}^{e}={\bf&space;J}_{{\bf&space;x}\oplus\delta\bf&space;x}^{e}\time{\bf&space;J}_{\delta\bf&space;x}^{{\bf&space;x}\oplus\delta\bf&space;x}.&space;(4)"/></a></center>

Voila.

The intermediate Jacobians (2-3) that `Ceres` requires are **not** available in **manif**
since it provide directly the final Jacobian detailed in `(1)`.

However, one still wants to use `manif` with his `Ceres`-based project.
For this reason, `manif` is compliant with `Ceres`
auto-differentiation and the
[`ceres::Jet`](http://ceres-solver.org/automatic_derivatives.html#dual-numbers-jets) type
to compute (2-3).

Below are presented two small examples illustrating how **manif** can be used
with `Ceres`.

## Example : A group-abstract `LocalParameterization`

Is shown here how one can implement a
`ceres::LocalParameterization`-derived class using **manif**,
that does the
<img src="https://latex.codecogs.com/svg.latex?\mathbf\mathcal{X}\oplus\mathbf\delta\bf&space;x"/>
for any group implemented in **manif** passed as a template parameter.

```cpp
template <typename _LieGroup>
class CeresLocalParameterizationFunctor
{
  using LieGroup = _LieGroup;
  using Tangent  = typename _LieGroup::Tangent;

  template <typename _Scalar>
  using LieGroupTemplate = typename LieGroup::template LieGroupTemplate<_Scalar>;

  template <typename _Scalar>
  using TangentTemplate = typename Tangent::template TangentTemplate<_Scalar>;

public:

  CeresLocalParameterizationFunctor() = default;
  virtual ~CeresLocalParameterizationFunctor() = default;

  template<typename T>
  bool operator()(const T* state_raw,
                  const T* delta_raw,
                  T* state_plus_delta_raw) const
  {
    const Eigen::Map<const LieGroupTemplate<T>> state(state_raw);
    const Eigen::Map<const TangentTemplate<T>>  delta(delta_raw);

    Eigen::Map<LieGroupTemplate<T>> state_plus_delta(state_plus_delta_raw);

    state_plus_delta = state + delta;

    return true;
  }
};
//
...
// Some typedef helpers
using CeresLocalParameterizationSO2 = CeresLocalParameterizationFunctor<SO2d>;
using CeresLocalParameterizationSE2 = CeresLocalParameterizationFunctor<SE2d>;
using CeresLocalParameterizationSO3 = CeresLocalParameterizationFunctor<SO3d>;
using CeresLocalParameterizationSE3 = CeresLocalParameterizationFunctor<SE3d>;
```

## Example : A small Ceres problem

This example highlights the use of the predefined `Ceres`
helper classes available with **manif**.  
In this example, we compute some average point from 4 points in `SE2`.

```cpp
// Tell ceres not to take ownership of the raw pointers
ceres::Problem::Options problem_options;
problem_options.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
problem_options.local_parameterization_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;

ceres::Problem problem(problem_options);

// We use a first manif helper that creates a ceres cost-function.
// The cost function computes the distance between
// the desired state and the current state

// Create 4 objectives which are 'close' in SE2.
std::shared_ptr<ceres::CostFunction> obj_pi_over_4   = manif::make_objective_autodiff<SE2d>(3, 3,    M_PI/4.);
std::shared_ptr<ceres::CostFunction> obj_3_pi_over_8 = manif::make_objective_autodiff<SE2d>(3, 1, 3.*M_PI/8.);
std::shared_ptr<ceres::CostFunction> obj_5_pi_over_8 = manif::make_objective_autodiff<SE2d>(1, 1, 5.*M_PI/8.);
std::shared_ptr<ceres::CostFunction> obj_3_pi_over_4 = manif::make_objective_autodiff<SE2d>(1, 3, 3.*M_PI/4.);

SE2d average_state(0,0,0);

/////////////////////////////////

// Add residual blocks to ceres problem
problem.AddResidualBlock( obj_pi_over_4.get(),
                          nullptr,
                          average_state.data() );

problem.AddResidualBlock( obj_3_pi_over_8.get(),
                          nullptr,
                          average_state.data() );

problem.AddResidualBlock( obj_5_pi_over_8.get(),
                          nullptr,
                           average_state.data() );

problem.AddResidualBlock( obj_3_pi_over_4.get(),
                          nullptr,
                          average_state.data() );

// We use a second manif helper that creates a ceres local parameterization
// for our optimized state block.

std::shared_ptr<ceres::LocalParameterization>
  auto_diff_local_parameterization =
    manif::make_local_parametrization_autodiff<SE2d>();

problem.SetParameterization( average_state.data(),
                             auto_diff_local_parameterization.get() );

// Run the solver!
ceres::Solver::Options options;
options.minimizer_progress_to_stdout = true;

ceres::Solver::Summary summary;
ceres::Solve(options, &problem, &summary);

std::cout << "summary:\n" << summary.FullReport() << "\n";

std::cout << "Average state:\nx:" << average_state.x()
          << "\ny:" << average_state.y()
          << "\nt:" << average_state.angle()
          << "\n\n";
```
