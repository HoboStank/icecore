# Contributors

Thank you to everyone who has helped make icecore better. Testing on your card, reporting a bug, suggesting an idea and fixing a word all count.

| Who | How they helped |
|---|---|
| [HoboStank](https://github.com/HoboStank) | started icecore |
| [RayJoeMan](https://github.com/RayJoeMan) | tested 1.0.0 on a Quadro RTX 4000, found the CUDA crash (#4) and fixed the Quadro readings (#2); reported that Live refused bigger models (#5) and tested the 1.1 fix on an 8 GB card; retested 1.3.0 with three cards and a 30B model on one 8 GB card (#3); tested 1.3.0 on a GTX 960M 2 GB laptop with Linux Mint, where icecore moved to Vulkan by itself (#42) |
| [zwehn](https://github.com/zwehn) | tested 1.0.1 on an RTX 3060 12 GB with Ubuntu and found that icecore didn't see the card there (#6) |
| [Gymnast4777](https://github.com/Gymnast4777) | tested 1.1.0-rc1 on an RTX 3090 24 GB with Windows and Qwen4 on Live, with careful speed numbers, and found that Qwen4 wouldn't load with 32 GB of memory until memory mapping was turned off (#23); then timed loading with and without the new switch in 1.4.0 (#23) |
| [Forrhouse](https://github.com/Forrhouse) | tester: RTX8000 48GB (#1) |
| [professorpalmer](https://github.com/professorpalmer) | tested 1.3.0 on rented Linux boxes with an RTX 3060 12 GB in Docker and found that without libgomp1 the start script says "no card" and installs a CPU build that can't start (#45), that Live says no settings fit when the fit calculator can't start (#46), and that three pages scroll a little at 1366x768 (#47); suggested showing a container's RAM and core limits on the Start page (#48) |
| [gldndragon77](https://github.com/gldndragon77) | tested 1.3.0 on Windows 11 with an RTX 3080 10 GB and a GTX 1650 4 GB, models in an Ollama store on another drive, and found that the model search stopped on an empty entry and passed over an Ollama store added by hand (#62) |

Everyone who opens an issue or has a pull request merged is added here automatically. Missing? Open an issue or a pull request adding yourself.
