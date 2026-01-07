# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
from . import configs, distributed, modules


def __getattr__(name: str):
	if name == "WanAnimate":
		from .animate import WanAnimate

		return WanAnimate
	if name == "WanI2V":
		from .image2video import WanI2V

		return WanI2V
	if name == "WanT2V":
		from .text2video import WanT2V

		return WanT2V
	if name == "WanTI2V":
		from .textimage2video import WanTI2V

		return WanTI2V
	if name == "WanS2V":
		from .speech2video import WanS2V

		return WanS2V
	raise AttributeError(name)


__all__ = [
	"configs",
	"distributed",
	"modules",
	"WanAnimate",
	"WanI2V",
	"WanT2V",
	"WanTI2V",
	"WanS2V",
]