<div align="center">

# XPINN Material Interface

**Domain-decomposed physics-informed networks (XPINN) for a wave crossing a material interface. A Kelvin–Voigt viscoacoustic "reservoir" is welded to an acoustic "basement". Each layer has its own network, and only displacement and stress continuity couple them. Two controlled experiments test how strongly to enforce the interface and when Fourier-feature inputs help.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SymPy](https://img.shields.io/badge/SymPy-3B5526?logo=sympy&logoColor=white)
![Error](https://img.shields.io/badge/rel._L2-0.55%25_(5_seeds)-d97742)

English · [Русский](README.ru.md)

</div>

---

$$u_{2,tt}-c_2^2u_{2,xx}-\nu\,u_{2,xxt}=f_2\ \ (0<x<a),\qquad u_{3,tt}-c_3^2u_{3,xx}=f_3\ \ (a<x<1),\qquad c_2=1,\ c_3=1.5,\ \nu=0.05,\ a=0.5 .$$

Perfect contact at $x=a$ means $[u]=0$ and $[\sigma]=\big(c_2^2u_{2,x}+\nu u_{2,xt}\big)-c_3^2u_{3,x}=0$. The manufactured solution satisfies both exactly, but its **strain jumps** ($u_x=1.2$ vs $0.56$ at $t=0$). The displacement has a kink that one smooth network would smear. So each layer gets its own $3\times32$ tanh network. The two networks interact only through the interface losses, evaluated at **shared** interface times.

<p align="center"><img src="results/figures/xpinn_diagram.png" width="88%" alt="XPINN diagram"></p>

## Results

| Model (2000 Adam steps, same samples and initial weights) | relative $L_2$ | RMS $[u]$ | RMS $[\sigma]$ |
|---|---|---|---|
| no interface loss, $(\lambda_u,\lambda_\sigma)=(0,0)$ | 1.23% ± 0.61% | 0.042 | 0.123 |
| **basic XPINN**, $(10,10)$ | **0.55% ± 0.05%** | 0.0088 | 0.021 |
| strong interface, $(100,100)$ | 1.08% ± 0.26% | **0.0048** | **0.0067** |
| Fourier features, $\sigma_B=1$ | 11% ± 5% | 0.046 | 0.059 |
| Fourier features, $\sigma_B=0.1$ | **0.37% ± 0.15%** | 0.0070 | 0.0058 |

Mean ± std over 5 initialisations (3 for the Fourier rows). Errors are on a held-out 101×101 grid, and jumps on 101 interface times that were not used in training.

<p align="center"><img src="results/figures/interface_weights.png" width="95%" alt="Interface jumps and strain for three weightings"></p>

- **The interface losses are what couples the physics.** Without them each network still fits its own PDE and data, so the field error is only 1–2%. But the stress jump is 6× larger, and the basement strain even has the wrong trend (right panel): nothing transmits the stress across $x=a$.
- **Stronger is not better.** Weight 100 gives the best contact (stress jump −3×) but **doubles** the field error at a fixed budget, because the interface terms take over the gradient. The best trade-off here is weight 10.
- **Whether Fourier features help depends on their scale $\sigma_B$.** At the textbook $\sigma_B=1$ the model is far worse within the same budget. Each feature multiplies a $k$-th derivative by $(2\pi|b|)^k$. So the third-order residual terms start large (initial loss $1.1\cdot10^4$ against 424), and training is slow. At $\sigma_B\le0.3$ the same idea lowers the error of the basic XPINN moderately.

<p align="center"><img src="results/figures/fourier_features.png" width="95%" alt="Fourier features: predictions, losses, error vs scale"></p>

## Verification first

- The reference fields, forcing terms and both contact conditions are checked symbolically (SymPy) and numerically in float64 with autograd on random points. PDE residuals and jumps are $\le4\cdot10^{-15}$, while the strain jump is $O(1)$, as it should be.
- Every loss component is logged raw and weighted. At initialisation the stress jump is about 40× the displacement jump, which is why the interface weights are studied explicitly.

<p align="center"><img src="results/figures/heldout_basic.png" width="95%" alt="Held-out evaluation of the basic XPINN"></p>

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/xpinn_interface.ipynb
```

The run takes about 12 minutes on an Apple M4 CPU: 35 trainings of about 19 s each. No GPU is needed.

```text
notebooks/xpinn_interface.ipynb      derivations, verification, all experiments, discussion (executed)
notebooks/xpinn_interface_ru.ipynb   the same notebook with Russian text
report/report_en.pdf                 5-page write-up (report_ru.pdf in Russian)
results/figures/  results/tables/    every figure and table the notebook produces
```

Related: [pinn-viscoacoustic-wave](https://github.com/AlisherKshtykenov/pinn-viscoacoustic-wave) (one PINN in a smoothly varying medium: divergence vs direct form) · [pinn-heat-equation](https://github.com/AlisherKshtykenov/pinn-heat-equation) (forward and inverse PINNs).

## License

[MIT](LICENSE)
