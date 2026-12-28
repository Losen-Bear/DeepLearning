"""Lazy group-to-module mapping for the complete framework."""

from importlib import import_module

_COMPONENTS = {
    "G01": "minidl.components.g01_tensor",
    "G02": "minidl.components.g02_arithmetic",
    "G03": "minidl.components.g03_autograd",
    "G04": "minidl.components.g04_matrix",
    "G05": "minidl.components.g05_modules",
    "G06": "minidl.components.g06_losses",
    "G07": "minidl.components.g07_optim_ann",
    "G08": "minidl.components.g08_conv",
    "G09": "minidl.components.g09_pool",
    "G10": "minidl.components.g10_cnn",
    "G11": "minidl.components.g11_regularization",
    "G12": "minidl.components.g12_embedding",
    "G13": "minidl.components.g13_rnn",
    "G14": "minidl.components.g14_lstm",
    "G15": "minidl.components.g15_gru",
    "G16": "minidl.components.g16_attention_ops",
    "G17": "minidl.components.g17_self_attention",
    "G18": "minidl.components.g18_encoder",
    "G19": "minidl.components.g19_decoder",
    "G20": "minidl.components.g20_checkpoint",
    "G21": "minidl.components.g21_upsampling",
    "G22": "minidl.components.g22_cross_attention",
}


def load_component(group):
    name = str(group).upper()
    if name not in _COMPONENTS:
        raise KeyError(f"Unknown group {group}")
    return import_module(_COMPONENTS[name])


def component_inventory():
    return dict(_COMPONENTS)
