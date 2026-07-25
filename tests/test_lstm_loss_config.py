"""Tests for LSTM configurable loss function."""

import pytest
from torch import nn
from models.deep_learning_model import LSTMConfig, build_loss_function


def test_default_config_returns_mse():
    config = LSTMConfig()
    loss = build_loss_function(config)
    assert isinstance(loss, nn.MSELoss)


def test_huber_config_returns_huber():
    config = LSTMConfig(loss_name="huber", huber_delta=1.5)
    loss = build_loss_function(config)
    assert isinstance(loss, nn.HuberLoss)
    assert loss.delta == 1.5


def test_unknown_loss_raises_value_error():
    config = LSTMConfig(loss_name="unknown_loss")
    with pytest.raises(ValueError, match="Unsupported loss_name"):
        build_loss_function(config)


def test_negative_or_zero_huber_delta_raises_value_error():
    config = LSTMConfig(loss_name="huber", huber_delta=0.0)
    with pytest.raises(ValueError, match="huber_delta must be positive"):
        build_loss_function(config)

    config2 = LSTMConfig(loss_name="huber", huber_delta=-1.0)
    with pytest.raises(ValueError, match="huber_delta must be positive"):
        build_loss_function(config2)


def test_config_defaults():
    config = LSTMConfig()
    assert config.loss_name == "mse"
    assert config.huber_delta == 2.0
