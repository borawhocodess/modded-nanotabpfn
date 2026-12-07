import argparse
import os
import platform
import random
import socket
import subprocess
import sys
import tomllib
import uuid
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from typing import Any

import numpy as np
import openml
import pandas as pd
import schedulefree
import torch
import torch._dynamo
import torch.nn.functional as F
from numpy.random import randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, OrdinalEncoder
from torch import nn


@dataclass
class ScriptConfig:
    type: str = "classification"
    experiments_dir: str = "workdir/experiments"
    seed: int = 11
    batch_size: int = 2
    steps: int = 8000
    datasets: int = 16000
    eval_every: int = 100
    grad_clip: float = 2.0


@dataclass
class PriorConfig:
    max_num_classes: int = 8
    binary_class_probability: float = 0.5
    max_row_permutations: int = 11
    max_cat_size: int = 100
    min_num_cols: int = 20
    max_num_cols: int = 20
    min_num_rows: int = 1000
    max_num_rows: int = 1000
    min_num_test_rows: int = 128
    max_num_test_rows: int = 128


@dataclass
class ModelConfig:
    l: int = 5
    a: int = 4
    e: int = 256
    h: int = 768
    o: int = 8
    feature_group_size: int = 5
    thinking_rows: int = 24
    residual_decay: float = 0.95


@dataclass
class OptimizerConfig:
    lr: float = 0.001
    adam_wd: float = 0.01
    adam_warmup: int = 1000
    muon_wd: float = 0.1
    muon_lr_scale: float = 0.1
    muon_momentum: float = 0.96
    muon_ns_steps: int = 5
    muon_ns_abc: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


@dataclass
class EvalConfig:
    seed: int = 11
    folds: int = 5
    max_features: int = 100
    max_samples: int = 1000


sc = ScriptConfig()
pc = PriorConfig()
mc = ModelConfig()
oc = OptimizerConfig()
ec = EvalConfig()

sc.steps = sc.datasets // sc.batch_size

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="test")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--steps", type=int, default=None)
args = parser.parse_args()

sc.seed = args.seed if args.seed is not None else sc.seed
sc.steps = args.steps if args.steps is not None else sc.steps

random.seed(sc.seed)
np.random.seed(sc.seed)
torch.manual_seed(sc.seed)
torch.set_float32_matmul_precision("high")
torch._dynamo.config.cache_size_limit = 128
assert torch.cuda.is_available()
device = "cuda"

start_ts = datetime.now(tz=UTC).astimezone()

with open(sys.argv[0], "r") as f:
    code = f.read()

with open("pyproject.toml", "rb") as f:
    version = tomllib.load(f)["project"]["version"]

tabarena_classification_tasks = [
    363613,  # ( 32769,   10) Amazon_employee_access
    363614,  # (   898,   39) anneal
    363616,  # ( 76000,  171) APSFailure
    363618,  # ( 45211,   14) bank-marketing
    363619,  # ( 10000,   11) Bank_Customer_Churn
    363620,  # (  3751, 1777) Bioresponse
    363621,  # (   748,    5) blood-transfusion-service-center
    363623,  # (  5000,   20) churn
    363624,  # (  9822,   86) coil2000_insurance_policies
    363626,  # (  1000,   21) credit-g
    363627,  # ( 30000,   24) credit_card_clients_default
    363628,  # (129880,   22) customer_satisfaction_in_airline
    363629,  # (   768,    9) diabetes
    363630,  # ( 71518,   48) Diabetes130US
    363632,  # ( 10999,   11) E-CommereShippingData
    363671,  # (  1500,    7) Fitness_Club
    363673,  # (150000,   11) GiveMeSomeCredit
    363674,  # (  2400,   31) hazelnut-spread-contaminant-detection
    363676,  # ( 10459,   24) heloc
    363677,  # (  3845, 1618) hiva_agnostic
    363679,  # ( 19158,   13) HR_Analytics_Job_Change_of_Data_Scientists
    363681,  # ( 12684,   25) in_vehicle_coupon_recommendation
    363682,  # (  1723,   14) Is-this-a-good-customer
    363683,  # ( 50000,  213) kddcup09_appetency
    363684,  # (  2240,   26) Marketing_Campaign
    363685,  # (  1014,    7) maternal_health_risk
    363689,  # (  7491,   87) NATICUSdroid
    363691,  # ( 12330,   18) online_shoppers_intention
    363694,  # (  5910,   65) polish_companies_bankruptcy
    363696,  # (  1054,   42) qsar-biodeg
    363699,  # ( 78053,   12) SDSS17
    363700,  # (  2584,   16) seismic-bumps
    363702,  # (  3190,   61) splice
    363704,  # (  4424,   37) students_dropout_and_academic_success
    363706,  # (  6819,   95) taiwanese_bankruptcy_prediction
    363707,  # (  1353,   10) website_phishing
    363711,  # (  1699,  112) MIC
    363712,  # ( 10885,   22) jm1
]


# Vendored from https://github.com/soda-inria/nanotabicl (prior.py) at 4a7f9c7
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025, Soda team @ Inria
# full license text: licenses/nanotabicl

# ----- Dataset sampling -----

def rand_dataset_plain(x_cat_sizes: list[int], y_cat_sizes: list[int], n_samples: int) -> dict[str, torch.Tensor]:
    # categorical sizes: 0 for numericals, >0 for categoricals with this cardinality.
    # ----- Create computation graph -----
    n_nodes = randlogint(2, 32+1)
    graph = rand_cauchy_graph(n_nodes)
    node_cat_sizes = [dict() for _ in range(n_nodes)]

    for feature_group, cat_sizes in [('x', x_cat_sizes), ('y', y_cat_sizes)]:
        feature_nodes = np.random.permutation(n_nodes)[:randint(1, n_nodes + 1)]
        feature_node_idxs = np.random.choice(feature_nodes, replace=True, size=len(cat_sizes))

        for idx, (node_idx, cat_size) in enumerate(zip(feature_node_idxs, cat_sizes)):
            node_cat_sizes[node_idx][f'{feature_group}_{idx}'] = cat_size

    # ----- Evaluate computation graph -----
    node_values = [None for _ in range(n_nodes)]
    columns = dict()
    for node_idx in range(n_nodes):
        parent_values = [node_values[parent] for parent in graph[node_idx]]
        node_values[node_idx], out_features = rand_node_func(node_cat_sizes[node_idx], parent_values, n_samples)
        columns.update(out_features)
    for col in columns.values():
        col[~torch.isfinite(col)] = 0  # fill nan/inf with zero
    return columns

def rand_dataset_filtered(x_cat_sizes: list[int], y_cat_sizes: list[int], n_samples: int) -> dict[str, torch.Tensor]:
    while True:
        tensors = rand_dataset_plain(x_cat_sizes, y_cat_sizes, n_samples)

        # ----- ExtraTrees filtering check -----
        X_np = torch.cat([t.float() for name, t in tensors.items() if name.startswith('x')], dim=-1).numpy()
        y = tensors['y_0']

        if y_cat_sizes[0] > 0:  # classification
            y = y.long().squeeze(-1)
            y = F.one_hot(y, num_classes=int(y.max().item() + 1)).float()  # (n, n_classes)
            y = y[:, :1] if y.shape[1] == 2 else y  # drop one dimension for binary to make it faster

        Y_np = y.float().cpu().numpy()

        # random_state=0 doesn't give OOB scores for all samples for some 133 <= n <= 257
        et = ExtraTreesRegressor(n_estimators=25, bootstrap=True, oob_score=True, n_jobs=1, random_state=1,
                                 max_depth=6).fit(X_np, Y_np[:, 0] if Y_np.shape[1] == 1 else Y_np)

        # compute improvement in MSE over mean prediction baseline per sample
        Yhat = et.oob_prediction_[:, None] if len(et.oob_prediction_.shape) == 1 else et.oob_prediction_  # (n, d)
        mask = ~np.isnan(Yhat).any(axis=1)  # keep only valid out-of-bag rows
        imp = ((Y_np[mask] - Y_np.mean(axis=0, keepdims=True)) ** 2 - (Y_np[mask] - Yhat[mask]) ** 2).sum(axis=1)
        idx = np.random.default_rng(0).integers(0, len(imp), size=(200, len(imp)))  # 200 bootstrap samples
        pval = float(np.mean(imp[idx].mean(axis=1) <= 0.0))  # vectorized bootstrap

        if pval < 0.05:
            return tensors

def rand_cat_sizes(n_features: int, max_cat_size: int = 100) -> list[int]:
    cat_fraction = np.clip(np.random.uniform(-0.5, 1.2), 0.0, 1.0)
    n_cat = round(n_features * cat_fraction)
    cat_size_limit = randlogint(2, max_cat_size + 1)
    return [0] * (n_features - n_cat) + [randlogint(2, cat_size_limit + 1) for _ in range(n_cat)]

# ----- Scalar sampling -----

def randlognum(low: float, high: float) -> float:
    return float(np.exp(np.random.uniform(np.log(low), np.log(high))))

def randlogint(low: float, high: float) -> int:
    return int(np.clip(np.floor(randlognum(low, high)).astype(int), low, high - 1))

def randbool() -> bool:
    return bool(np.random.uniform() < 0.5)

def randchoice(options: list) -> Any:
    return options[randint(0, len(options))]

# ----- Random graph -----

def rand_cauchy_graph(n_nodes: int) -> list[list[int]]:  # returns list of parent node idxs for each node
    output_importances = torch.empty(n_nodes).cauchy_()
    input_importances = torch.empty(n_nodes).cauchy_()
    logits = np.random.standard_cauchy() + output_importances[None, :] + input_importances[:, None]
    adjacency_matrix = torch.rand_like(logits) <= torch.sigmoid(logits)
    return [[i_in for i_in in range(i_out) if adjacency_matrix[i_in, i_out]] for i_out in range(n_nodes)]

# ----- Random node function -----

def rand_node_func(cat_sizes: dict[str, int], xs: list[torch.Tensor], n_samples: int):
    n_features = sum(max(csz, 1) for csz in cat_sizes.values()) + randlogint(1, 32)
    x = rand_points(n_samples, n_features) if len(xs) == 0 else rand_multi_func(xs, n_features)
    weights = rand_weights(1, x.shape[1])
    x = l2_normalize(standardize(x) * (weights / weights.square().mean().sqrt()))

    out_features = dict()
    start_idx = 0
    for name, cat_size in cat_sizes.items():
        end_idx = start_idx + max(cat_size, 1)
        x[:, start_idx:end_idx], out_features[name] = rand_converter(x[:, start_idx:end_idx], cat_size)
        start_idx = end_idx

    return x * randlognum(0.1, 10.0), out_features

# ----- Random converter -----

def rand_converter(x: torch.Tensor, cat_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    if cat_size <= 0:  # numerical case is easy
        return x, (x if randbool() else rand_kumaraswamy_act(x))

    mode = randchoice(["neigh_id", "neigh_disc", "neigh_func", "neigh_int", "softmax_id", "softmax_disc", "softmax_int"])

    if mode.startswith('softmax'):
        x = randlognum(0.1, 10) * standardize(x) + torch.log(rand_weights(1, x.shape[1]) + 1e-4)
        x[~torch.isfinite(x)] = 0.0  # this is a dirty fix to avoid errors in torch.multinomial
        x_idxs = torch.multinomial(torch.softmax(x, dim=-1), num_samples=1, replacement=True)
        x_disc = rand_points(cat_size, cat_size)[x_idxs.squeeze(-1)]
    else:  # neighbor-based
        centers = x[torch.randperm(len(x))[:cat_size]]
        x_idxs = torch.cdist(x, centers, p=randlognum(0.5, 4.0)).argmin(dim=-1)[:, None]  # nearest center idx
        x_disc = centers[x_idxs.squeeze(-1)]

    if mode.endswith('_disc'):  # transform x for further use in the graph
        x = x_disc
    elif mode.endswith('_func'):  # don't have this for softmax because x_disc is already random for softmax
        x = rand_func(x_disc, cat_size, only_cheap=True)
    elif mode.endswith('_int'):
        x = x_idxs.float()  # x_idxs.float() is 1 column, it's going to be broadcasted

    return x, x_idxs

# ----- Random multi-function -----

def rand_multi_func(xs: list[torch.Tensor], d_out: int):
    if randbool():
        return rand_func(torch.cat(xs, dim=-1), d_out)  # concatenate before random function
    out_cat = torch.stack([rand_func(x, d_out) for x in xs], dim=0)
    agg = randchoice([torch.sum, torch.prod, torch.max, torch.logsumexp])(out_cat, dim=0)
    return agg.values if isinstance(agg, tuple) else agg  # torch.max returns a namedtuple

# ----- Random function -----

def rand_func(x: torch.Tensor, d_out: int, only_cheap: bool = False) -> torch.Tensor:
    cheap_funcs = [rand_lin_func, rand_quad_func, rand_gp_func, rand_tree_func, rand_discretization_func]
    func = randchoice(cheap_funcs if only_cheap else cheap_funcs + [rand_mlp_func, rand_em_func, rand_prod_func])
    return func(x, d_out)

def rand_lin_func(x: torch.Tensor, d_out: int) -> torch.Tensor:
    return x @ (rand_matrix(1, d_out, x.shape[1])[0].t())

def rand_quad_func(x: torch.Tensor, d_out: int) -> torch.Tensor:
    idxs = torch.randperm(x.shape[1])[:20] if x.shape[1] > 20 else torch.arange(x.shape[1])  # drop x columns if needed
    tensor_3d = rand_matrix(d_out, len(idxs) + 1, len(idxs) + 1)
    x = torch.cat([x[:, idxs], torch.ones(x.shape[0], 1)], dim=-1)  # append ones to get constant + linear terms
    return torch.einsum("oij,bi,bj->bo", tensor_3d, x, x)

def rand_mlp_func(x: torch.Tensor, d_out: int) -> torch.Tensor:
    hidden_width = randlogint(1, 128)
    x = x if randbool() else rand_act(x)
    for _ in range(randlogint(1, 4)-1): # loop over layers except last one
        x = rand_act(rand_lin_func(x, hidden_width))
    x = rand_lin_func(x, d_out)
    return x if randbool() else rand_act(x)

def rand_tree_func(x: torch.Tensor, d_out: int) -> torch.Tensor:
    n_trees = randlogint(1, 128)
    depth = randint(1, 8)
    feature_imp = torch.clamp(x.std(dim=0, correction=0), 1e-8)
    feature_imp[~torch.isfinite(feature_imp)] = 1e-8
    split_dims = torch.multinomial(feature_imp, n_trees * depth, replacement=True)
    split_points = x[torch.randint(x.shape[0], size=(n_trees * depth,)), split_dims]
    split_sides = (x[:, split_dims] > split_points).reshape(x.shape[0], n_trees, depth)
    leaf_idxs = torch.einsum("btd,d->bt", split_sides.long(), 2 ** torch.arange(depth, dtype=torch.long))
    tree_idxs = torch.arange(n_trees, dtype=torch.long).expand(x.shape[0], n_trees)
    leaf_values = torch.randn(n_trees, 2 ** depth, d_out)  # Gaussian points -> avoid recursion
    return leaf_values[tree_idxs, leaf_idxs].mean(dim=1)  # mean_tree leaf_values[tree, leaf_idxs[batch, tree], d]

def rand_discretization_func(x: torch.Tensor, d_out: int) -> torch.Tensor:
    n_centers = x.shape[0] if x.shape[0] <= 2 else randlogint( 2, min(x.shape[0], 256))
    centers = x[torch.randperm(len(x), device=x.device)[:n_centers]]
    targets = rand_lin_func(centers, d_out)  # transformed version of centers, for output with d_out dimensions
    dists = torch.cdist(x, centers, p=randlognum(0.5, 4.0))
    closest_idx = dists.argmin(dim=-1)
    return targets[closest_idx]

def rand_gp_func(x: torch.Tensor, d_out: int, n_freqs: int = 256) -> torch.Tensor:
    a = randlognum(2.0, 20.0)  # global decay rate a > 1

    if randbool():  # use standard kernel
        input_tfm = torch.randn(x.shape[1], x.shape[1]) * rand_weights(1, x.shape[1]).t()
        u = torch.clamp(torch.rand(n_freqs), 1e-6, 1 - 1e-6)  # clip to avoid trouble with inverse CDF
        invcdf = torch.pow(u, 1 / (1 - a)) - 1.0  # see the paper
        freqs = torch.randn(x.shape[1], n_freqs)
        freqs *= invcdf[None, :] / freqs.norm(dim=0, keepdim=True)  # invcdf for the radial component
        freqs = randlognum( 0.5, 10.0) * input_tfm @ freqs  # sample global lengthscale for the kernel
    else:  # use product kernel, no specialized input transform etc.
        u = torch.clamp(torch.rand(x.shape[1], n_freqs), 1e-6, 1 - 1e-6)  # avoid too much trouble with inverse CDF
        freqs = torch.pow(u, 1 / (1 - a)) - 1.0

    bias = 2 * np.pi * torch.rand(1, n_freqs)
    weights = torch.randn(n_freqs, d_out) / np.sqrt(n_freqs)
    return torch.cos(x @ freqs + bias) @ weights

def rand_em_func(x: torch.Tensor, d_out: int) -> torch.Tensor:
    n_ind = randlogint(2, max(16, 2 * d_out) + 1)  # need to have >= 2 outputs, otherwise softmax is constant
    x_ind = x[torch.randint(x.shape[0], size=(n_ind,))] + torch.randn(n_ind, x.shape[1])  # centers with some noise
    stds = torch.exp(torch.rand(1) * torch.randn(1, n_ind))  # random standard deviations
    consts = -torch.log(2 * torch.pi * stds ** 2) * (x.shape[-1] / 2)  # const term of Gaussian log-prob
    dists = torch.cdist(x, x_ind, p=randlognum(1.0, 4.0))  # matrix of distances
    logits = consts - torch.clamp(dists / stds, min=0.0) ** np.random.uniform(1.0, 2.0)  # generalized exponent
    return rand_lin_func(torch.softmax(logits, dim=-1), d_out)  # transform to d_out with linear function

def rand_prod_func(x: torch.Tensor, d_out: int) -> torch.Tensor:
    return rand_func(x, d_out, only_cheap=True) * rand_func(x, d_out, only_cheap=True)  # only_cheap -> no recursion

# ----- Random activation -----

def rand_act(x: torch.Tensor) -> torch.Tensor:
    return standardize(rand_plain_act(rand_rescale(standardize(x))))

def rand_plain_act(x: torch.Tensor) -> torch.Tensor:
    return randchoice([lambda x: randchoice(acts)(x)] * 4 + [rand_power_relu_act, rand_power_act])(x)

acts = [ # TabICLv1
    lambda x: x, torch.tanh, F.leaky_relu, F.elu, F.selu, F.silu, F.relu, F.softplus, F.relu6, F.hardtanh, torch.sign,
    torch.exp, torch.sin, torch.square, torch.abs,
    lambda x: (x >= 0.0).float(), lambda x: torch.exp(-(x**2)), lambda x: (torch.abs(x) <= 1.0).float(),
    # extra TabPFNv2 (some are unclear: power?, smooth relu might be softplus)
    lambda x: torch.log(torch.clamp(torch.abs(x), min=1e-6)),  # unclear how to handle log, here we do clamp+abs
    F.sigmoid, torch.round, lambda x: x - torch.floor(x),  # modulo
    lambda x: torch.argsort(torch.argsort(x, dim=-1), dim=-1).float(),  # converts x to ranks
    # new in TabICLv2
    F.logsigmoid, lambda x: F.softmax(x, dim=-1),
    lambda x: (x == torch.max(x, dim=-1, keepdim=True).values).float(),  # argmax
    lambda x: torch.argsort(x, dim=-1).float(),
]

def rand_power_relu_act(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x) ** randlognum(0.1, 10.0)

def rand_power_act(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (x.abs() ** randlognum(0.1, 10.0))

def standardize(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True, correction=0) + 1e-4)

def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / (x.square().sum(dim=-1).mean().sqrt() + 1e-8)

def rand_rescale(x: torch.Tensor) -> torch.Tensor:
    # take random datapoints for shifts, so that activations like ReLU are not always zero
    bias = -x[torch.randint(x.shape[0], size=(x.shape[1],)), torch.arange(x.shape[1])][None, :]
    return randlognum(1e-0, 1e1) * (x + bias)

def rand_kumaraswamy_act(x: torch.Tensor) -> torch.Tensor:
    a, b = (randlognum(0.2, 5) for _ in range(2))
    min, max = x.min(dim=0).values, x.max(dim=0).values
    x = torch.clamp((x - min) / (max - min + 1e-30), 0.0, 1.0)
    return 1.0 - (1.0 - x ** a) ** b

# ----- Random matrix -----

def row_normalize(matrix: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    return matrix / (eps + matrix.norm(dim=-1, keepdim=True))

def rand_matrix(n_batch: int, n: int, m: int, no_act: bool = False) -> torch.Tensor:
    no_act_types = [torch.randn, rand_weights_matrix, rand_singular_values_matrix, rand_kernel_matrix]
    matrix = randchoice(no_act_types if no_act else no_act_types + [rand_activation_matrix])(n_batch, n, m)
    return row_normalize(matrix + 1e-6 * torch.randn(n_batch, n, m), eps=1e-6)

def rand_weights_matrix(n_batch: int, n: int, m: int) -> torch.Tensor:
    matrix = rand_weights(n_batch * n, m).reshape(n_batch, n, m)
    return row_normalize(matrix * torch.randn_like(matrix), eps=1e-6)  # multiply by Gaussian -> allow negative weights

def rand_singular_values_matrix(n_batch: int, n: int, m: int) -> torch.Tensor:
    U, D, V = torch.randn(n_batch, n, min(n, m)), rand_weights(n_batch, min(n, m)), torch.randn(n_batch, min(n, m), m)
    return (U * D[:, None, :]) @ V  # SVD, but Gaussian matrix is cheaper than orthogonal and still rotation-invariant

def rand_kernel_matrix(n_batch: int, n: int, m: int) -> torch.Tensor:
    # use Laplace kernel in d=3 (arbitrary choice)
    points = rand_gauss_mixture_points(n_batch * (n + m), 3).reshape(n_batch, n + m, 3)
    dists = randlognum(0.1, 10.0) * torch.cdist(points[:, :n], points[:, n:])
    return torch.exp(-dists) * torch.sign(torch.randn(n_batch, n, m))

def rand_activation_matrix(n_batch: int, n: int, m: int) -> torch.Tensor:
    # rand_plain_act: no standardize -> works with n_batch=1. no_act: avoids infinite recursion
    matrix = rand_plain_act(rand_matrix(n_batch, n, m, no_act=True).reshape(n_batch, n * m)).reshape(n_batch, n, m)
    return matrix + 1e-3 * torch.randn_like(matrix)

# ----- Random points -----

def rand_points(n_batch: int, n: int) -> torch.Tensor:
    return rand_func(randchoice([rand_cov_points, torch.randn, rand_unif_points, rand_circle_points])(n_batch, n), n)

def rand_cov_points(n_batch: int, n: int) -> torch.Tensor:
    return randchoice([rand_unif_points, torch.randn])(n_batch, n) @ (torch.randn(n, n) * rand_weights(1, n)).t()

def rand_unif_points(n_batch: int, n: int) -> torch.Tensor:
    return 2 * torch.rand(n_batch, n) - 1.0

def rand_circle_points(n_batch: int, n: int) -> torch.Tensor:
    # radial density is proportional to r^{n-1}, so radial CDF is F(r) = r^n, inverse CDF is r = u^{1/n}
    return (torch.rand(n_batch, 1) ** (1 / n)) * row_normalize(torch.randn(n_batch, n))  # radial * uniform angular

def rand_gauss_mixture_points(n_batch: int, n: int) -> torch.Tensor:
    n_centers = randlogint(1, 16)
    center_idxs = torch.multinomial(rand_weights(1, n_centers).squeeze(0), num_samples=n_batch, replacement=True)
    matrices = torch.randn(n_centers, n, n) * rand_weights(n_centers, n)[:, None, :]
    # multiply by random factors, which themselves have random mean and random std
    matrices = matrices * torch.exp(torch.randn(1) + torch.randn(1) * torch.randn(n_centers, 1, 1))
    # this can use a large amount of RAM, so it's not used in rand_points()
    return torch.randn(n_centers, n)[center_idxs] + (matrices[center_idxs] @ torch.randn(n_batch, n, 1)).squeeze(-1)

# ----- Random weights -----

def rand_weights(n_batch: int, n: int) -> torch.Tensor:
    decay_rate = torch.as_tensor(np.exp(np.random.uniform(np.log(0.1 / np.log(1+n)), np.log(6), size=n_batch))).float()
    base_weights = torch.linspace(1.0, n, n)
    log_weights = -decay_rate[:, None] * torch.log(base_weights)
    std_scale = torch.as_tensor(np.exp(np.random.uniform(np.log(1e-4), np.log(10), size=n_batch))).float()
    logits = log_weights + std_scale[:, None] * torch.randn(n_batch, n)
    logits = torch.stack([logits[i, torch.randperm(n)] for i in range(n_batch)], dim=0)  # no batch randperm available
    return np.sqrt(n) * row_normalize(torch.softmax(logits, dim=-1))


class NanoTabICLPrior:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        assert self.config.max_num_test_rows < self.config.min_num_rows

    def batch_hyperparameters(self):
        c = self.config
        self.num_cols = int(np.random.randint(c.min_num_cols, c.max_num_cols + 1))
        self.num_rows = int(np.random.randint(c.min_num_rows, c.max_num_rows + 1))
        self.num_test_rows = int(np.random.randint(c.min_num_test_rows, c.max_num_test_rows + 1))
        self.sep = self.num_rows - self.num_test_rows

    def dataset_hyperparameters(self):
        c = self.config
        self.max_cat_size = c.max_cat_size
        binary = c.max_num_classes == 2 or np.random.rand() < c.binary_class_probability
        self.num_classes = 2 if binary else int(np.random.randint(3, c.max_num_classes + 1))
        self.max_row_permutations = c.max_row_permutations

    def target(self, columns):
        x = torch.cat([columns[f"x_{i}"] for i in range(self.num_cols)], dim=-1)
        y = columns["y_0"].squeeze(-1).long().unique(return_inverse=True)[1]
        return x.float(), y.float()

    def dataset(self):
        self.dataset_hyperparameters()
        while True:
            columns = rand_dataset_filtered(
                x_cat_sizes=rand_cat_sizes(self.num_cols, max_cat_size=self.max_cat_size),
                y_cat_sizes=[self.num_classes],
                n_samples=self.num_rows,
            )
            x, y = self.target(columns)
            for _ in range(self.max_row_permutations):
                if len(y.unique()) == len(y[: self.sep].unique()):
                    return x, y
                perm = torch.randperm(y.shape[0])
                x, y = x[perm], y[perm]

    def batch(self, batch_size):
        self.batch_hyperparameters()
        datasets = [self.dataset() for _ in range(batch_size)]
        x = torch.stack([d[0] for d in datasets]).to(self.device)
        y = torch.stack([d[1] for d in datasets]).to(self.device)
        sep = self.sep
        return x[:, :sep], y[:, :sep], x[:, sep:], y[:, sep:]


class PriorDataLoader:
    def __init__(self, prior, batch_size):
        self.prior = prior
        self.batch_size = batch_size

    def __iter__(self):
        while True:
            yield self.prior.batch(self.batch_size)


class ModdedNanoTabPFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config
        self.config = config
        self.feature_encoder = FeatureEncoder(c.e, feature_group_size=c.feature_group_size)
        self.target_encoder = TargetEncoder(c.e)
        self.transformer_encoder = TransformerEncoderStack(c.l, c.a, c.e, c.h, residual_decay=c.residual_decay)
        self.decoder = Decoder(c.e, c.h, c.o)
        self.thinking_rows = c.thinking_rows
        self.row_tokens = nn.Parameter(torch.empty(c.thinking_rows, c.e))
        nn.init.normal_(self.row_tokens)

    def forward(self, X_train, y_train, X_test):
        sep = X_train.shape[1]
        x_src = torch.cat([X_train, X_test], dim=1)
        y_src = y_train.unsqueeze(-1)
        x_src = self.feature_encoder(x_src, sep)
        num_rows = x_src.shape[1]
        y_src = self.target_encoder(y_src, num_rows)
        src = torch.cat([x_src, y_src], 2)
        b, _r, c, _e = src.shape
        thinking = self.row_tokens.unsqueeze(0).unsqueeze(2).expand(b, -1, c, -1)
        src = torch.cat([thinking, src], dim=1)
        sep = sep + self.thinking_rows
        output = self.transformer_encoder(src, sep)
        output = output[:, sep:, :-1, :].mean(dim=2)
        output = self.decoder(output)
        return output


class FeatureEncoder(nn.Module):
    def __init__(self, e, feature_group_size):
        super().__init__()
        self.feature_group_size = feature_group_size
        self.linear_layer = nn.Linear(feature_group_size, e)

    def forward(self, x, sep):
        n_cols = x.shape[-1]
        idxs = torch.arange(n_cols, dtype=torch.long, device=x.device)
        x = torch.stack([x[:, :, (idxs + (2**i - 1)) % n_cols] for i in range(self.feature_group_size)], dim=-1)
        mean = x[:, :sep].mean(dim=1, keepdim=True)
        std = x[:, :sep].std(dim=1, keepdim=True) + 1e-8
        x = (x - mean) / std
        x = torch.clip(x, min=-100, max=100)
        return self.linear_layer(x)


class TargetEncoder(nn.Module):
    def __init__(self, e):
        super().__init__()
        self.linear_layer = nn.Linear(1, e)

    def forward(self, y_train, num_rows):
        mean = y_train.mean(dim=1, keepdim=True)
        padding = mean.repeat(1, num_rows - y_train.shape[1], 1)
        y = torch.cat([y_train, padding], dim=1)
        y = y.unsqueeze(-1)
        return self.linear_layer(y)


class TransformerEncoderStack(nn.Module):
    def __init__(self, l, a, e, h, residual_decay):
        super().__init__()
        self.residual_decay = residual_decay
        self.transformer_blocks = nn.ModuleList()
        for _ in range(l):
            self.transformer_blocks.append(TransformerEncoderLayer(a, e, h))

    def forward(self, x, sep):
        for i, block in enumerate(self.transformer_blocks):
            x = x * (self.residual_decay**i)
            x = block(x, sep=sep)
        return x


class TransformerEncoderLayer(nn.Module):
    def __init__(self, a, e, h, eps=1e-5):
        super().__init__()
        self.num_heads = a
        self.head_dim = e // a
        assert e % a == 0, "Embedding size must be divisible by heads"

        self.qkv_datapoints = nn.Linear(e, 3 * e)
        self.qkv_features = nn.Linear(e, 3 * e)

        self.linear1 = nn.Linear(e, h)
        self.linear2 = nn.Linear(h, e)

        self.norm1 = nn.RMSNorm(e, eps=eps)
        self.norm2 = nn.RMSNorm(e, eps=eps)
        self.norm3 = nn.RMSNorm(e, eps=eps)

    @torch.compile(dynamic=True)
    def forward(self, src, sep):
        b, r, c, e = src.shape

        x = src.reshape(b * r, c, e)
        res = x
        x = self.norm1(x)

        qkv = self.qkv_features(x)
        qkv = qkv.reshape(b * r, c, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(b * r, c, e)

        src = res + x
        src = src.reshape(b, r, c, e)

        x = src.transpose(1, 2).reshape(b * c, r, e)
        res = x
        x = self.norm2(x)

        qkv = self.qkv_datapoints(x)
        qkv = qkv.reshape(b * c, r, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q_left, q_right = q.split([sep, r - sep], dim=2)

        k_train = k[:, :, :sep, :]
        v_train = v[:, :, :sep, :]

        x_left = F.scaled_dot_product_attention(q_left, k_train, v_train)
        x_right = F.scaled_dot_product_attention(q_right, k_train, v_train)

        x = torch.cat([x_left, x_right], dim=2)
        x = x.transpose(1, 2).reshape(b * c, r, e)

        src = res + x
        src = src.reshape(b, c, r, e).transpose(2, 1)

        x = self.norm3(src)
        x = self.linear2(F.gelu(self.linear1(x)))
        src = src + x

        return src


class Decoder(nn.Module):
    def __init__(self, e, h, o):
        super().__init__()
        self.linear1 = nn.Linear(e, h)
        self.linear2 = nn.Linear(h, o)

    def forward(self, x):
        return self.linear2(F.gelu(self.linear1(x)))


@torch.compile
def zeropower_via_newtonschulz5(G, steps, abc, eps=1e-7):
    assert len(G.shape) == 2
    a, b, c = abc
    X = G.bfloat16()
    X /= X.norm() + eps
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = A @ X
        X = a * X + b * B + c * A @ B
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


@torch.compile
def zeropower_via_newtonschulz5_batched(G, steps, abc, eps=1e-7):
    a, b, c = abc
    X = G.bfloat16()
    X /= X.norm(dim=(1, 2), keepdim=True) + eps
    if X.size(1) > X.size(2):
        X = X.transpose(1, 2)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = A @ X
        X = a * X + b * B + c * A @ B
    if G.size(1) > G.size(2):
        X = X.transpose(1, 2)
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """
    code adapted from: https://github.com/KellerJordan/modded-nanogpt/commit/b356a1f
    """

    def __init__(self, params, config):
        super().__init__(params, {})
        self.config = config

    def step(self):
        c = self.config
        lr = c.muon_lr_scale * c.lr
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(c.muon_momentum).add_(g)
                g = g.add(buf, alpha=c.muon_momentum)
                if g.size(0) == 3 * g.size(1):
                    g_batched = g.view(3, g.size(1), g.size(1))
                    g_new = zeropower_via_newtonschulz5_batched(g_batched, steps=c.muon_ns_steps, abc=c.muon_ns_abc)
                    g = g_new.view(3 * g.size(1), g.size(1))
                    scale = g.size(1) ** 0.5
                else:
                    g = zeropower_via_newtonschulz5(g, steps=c.muon_ns_steps, abc=c.muon_ns_abc)
                    scale = max(g.size(0), g.size(1)) ** 0.5
                p.data.add_(g, alpha=-lr * scale)
                if c.muon_wd > 0:
                    p.data.mul_(1 - lr * c.muon_wd)


class ModdedNanoTabPFNClassifier:
    def __init__(self, model):
        device = "cuda"
        self.model = model.to(device)
        self.device = device

    @staticmethod
    def get_feature_preprocessor(X):
        X = pd.DataFrame(X)
        num_mask = []
        cat_mask = []
        for col in X.columns:
            informative = X[col].nunique() > 1
            parses = pd.to_numeric(X[col], errors="coerce").notna().sum() == X[col].notna().sum()
            num_mask.append(informative and parses)
            cat_mask.append(informative and not parses)

        num_steps = [
            ("to_numeric", FunctionTransformer(lambda x: pd.DataFrame(x).apply(pd.to_numeric, errors="coerce"))),
            ("imputer", SimpleImputer(strategy="mean")),
        ]
        cat_steps = [
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)),
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
        transformers = [
            ("num", Pipeline(num_steps), np.array(num_mask)),
            ("cat", Pipeline(cat_steps), np.array(cat_mask)),
        ]
        return ColumnTransformer(transformers)

    def fit(self, X_train, y_train):
        self.feature_preprocessor = self.get_feature_preprocessor(X_train)
        self.X_train = self.feature_preprocessor.fit_transform(X_train)
        self.y_train = y_train
        self.num_classes = max(set(y_train)) + 1

    def predict(self, X_test):
        predicted_probabilities = self.predict_proba(X_test)
        return predicted_probabilities.argmax(axis=1)

    def predict_proba(self, X_test):
        x_test = self.feature_preprocessor.transform(X_test)
        with torch.no_grad():
            x_train = torch.from_numpy(self.X_train).unsqueeze(0).to(torch.float).to(self.device)
            y_train = torch.from_numpy(self.y_train).unsqueeze(0).to(torch.float).to(self.device)
            x_test = torch.from_numpy(x_test).unsqueeze(0).to(torch.float).to(self.device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = self.model(x_train, y_train, x_test).squeeze(0)
                out = out[:, : self.num_classes]
                probabilities = F.softmax(out, dim=1)

            return probabilities.to("cpu").numpy()


def evaluate(model, tasks, config):
    clf = ModdedNanoTabPFNClassifier(model)
    aucs = []

    for task_id in tasks:
        task = openml.tasks.get_task(task_id, download_splits=False)

        dataset = task.get_dataset(download_data=False)
        X, y, _, _ = dataset.get_data(target=task.target_name, dataset_format="dataframe")

        len_features = X.shape[1]
        if len_features > config.max_features:
            rng = np.random.default_rng(config.seed)
            feature_choices = rng.choice(len_features, size=config.max_features, replace=False)
            X = X.iloc[:, feature_choices]

        if len(X) > config.max_samples:
            _, X, _, y = train_test_split(X, y, test_size=config.max_samples, stratify=y, random_state=config.seed)
            X = X.reset_index(drop=True)
            y = y.reset_index(drop=True)

        cv = StratifiedKFold(n_splits=config.folds, shuffle=True, random_state=config.seed)

        targets = []
        probabilities = []

        for train_indices, test_indices in cv.split(X, y):
            X_train = X.iloc[train_indices].to_numpy()
            y_train = y.iloc[train_indices].to_numpy()
            X_test = X.iloc[test_indices].to_numpy()
            y_test = y.iloc[test_indices].to_numpy()

            label_encoder = LabelEncoder()
            y_train = label_encoder.fit_transform(y_train)
            y_test = label_encoder.transform(y_test)
            targets.append(y_test)

            clf.fit(X_train, y_train)
            y_proba = clf.predict_proba(X_test)
            if y_proba.shape[1] == 2:
                y_proba = y_proba[:, 1]
            probabilities.append(y_proba)

        y_true = np.concatenate(targets, axis=0)
        y_proba = np.concatenate(probabilities, axis=0)

        auc = roc_auc_score(y_true, y_proba, multi_class="ovr") if y_proba.ndim > 1 else roc_auc_score(y_true, y_proba)
        aucs.append(auc)

    return aucs


def print0(s, console=False):
    with open(log_path, "a") as f:
        if console:
            print(s)
        print(s, file=f)


prior = NanoTabICLPrior(config=pc, device=device)
loader = PriorDataLoader(prior=prior, batch_size=sc.batch_size)
batches = iter(loader)

model = ModdedNanoTabPFN(config=mc).to(device)

muon_p = []
adam_p = []
for name, p in model.named_parameters():
    if p.ndim != 2:
        adam_p.append(p)
    elif "transformer_encoder" in name:
        muon_p.append(p)
    else:
        adam_p.append(p)

optimizer_muon = Muon(muon_p, config=oc)
optimizer_adam = schedulefree.AdamWScheduleFree(adam_p, lr=oc.lr, weight_decay=oc.adam_wd, warmup_steps=oc.adam_warmup)

optimizers = [optimizer_muon, optimizer_adam]

criterion = nn.CrossEntropyLoss()

ts = start_ts.strftime("%y%m%d-%H%M%S")
uid = uuid.uuid4().hex[:8]
e_name = args.name.strip()
e_id = f"{ts}-{uid}-{e_name}" if e_name else f"{ts}-{uid}"
e_root = os.path.join(sc.experiments_dir, e_name) if e_name else sc.experiments_dir
e_dir = os.path.join(e_root, e_id)
os.makedirs(e_dir, exist_ok=True)
log_path = os.path.join(e_dir, f"{e_id}-log.txt")
ckpt_path = os.path.join(e_dir, f"{e_id}-ckpt.pth")

print0(code)
print0("=" * 100)
print0(f"start timestamp: {start_ts.strftime('%Y-%m-%d %H:%M:%S')}", console=True)
print0(f"host: {socket.gethostname()}")
print0(f"platform: {platform.platform()}")
print0(f"python: {sys.version}")
print0(f"torch: {torch.version.__version__}")
print0(f"cuda: {torch.version.cuda}")
print0(subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False).stdout)
print0("=" * 100)

total_loss = 0.0

for step in range(1, sc.steps + 1):
    model.train()
    optimizer_adam.train()

    x_train, y_train, x_test, y_test = next(batches)

    for opt in optimizers:
        opt.zero_grad(set_to_none=True)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(x_train, y_train, x_test)
        output = output.reshape(-1, output.shape[-1])
        targets = y_test.reshape((-1,)).to(torch.long)
        loss = criterion(output, targets)

    loss.backward()

    total_loss += loss.detach()

    torch.nn.utils.clip_grad_norm_(model.parameters(), sc.grad_clip)
    for opt in optimizers:
        opt.step()

    if step % sc.eval_every != 0:
        continue

    mean_loss = (total_loss / sc.eval_every).cpu().item()
    total_loss = 0.0

    model.eval()
    optimizer_adam.eval()

    aucs = evaluate(model, tabarena_classification_tasks, config=ec)
    avg_auc = sum(aucs) / len(aucs)

    run_time = (datetime.now(tz=UTC) - start_ts).total_seconds() / 60

    print0(
        f"s:{step}/{sc.steps} r_t:{run_time:.2f}m μ_l:{mean_loss:.2f} avg_roc_auc:{avg_auc}",
        console=True,
    )

    ckpt = {
        "version": version,
        "timestamp": ts,
        "uid": uid,
        "type": sc.type,
        "arch": asdict(model.config),
        "model": model.state_dict(),
    }
    torch.save(ckpt, ckpt_path)

print0("=" * 100)
print0("script config:")
for f in fields(ScriptConfig):
    print0(f"  {f.name}: {getattr(sc, f.name)}")
print0("prior config:")
for f in fields(PriorConfig):
    print0(f"  {f.name}: {getattr(pc, f.name)}")
print0("model config:")
for f in fields(ModelConfig):
    print0(f"  {f.name}: {getattr(mc, f.name)}")
print0("optimizer config:")
for f in fields(OptimizerConfig):
    print0(f"  {f.name}: {getattr(oc, f.name)}")
print0("eval config:")
for f in fields(EvalConfig):
    print0(f"  {f.name}: {getattr(ec, f.name)}")
print0("=" * 100)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print0(f"params: {total_params:,} (trainable: {trainable_params:,})")
print0("=" * 100)
print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB", console=True)
print0(f"peak memory reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
print0("=" * 100)
end_ts = datetime.now(tz=UTC).astimezone()
print0(f"end timestamp: {end_ts.strftime('%Y-%m-%d %H:%M:%S')}", console=True)
print0(f"script runtime: {(end_ts - start_ts).total_seconds() / 60:.2f} mins")
print0(f"experiment done: {e_id}", console=True)
