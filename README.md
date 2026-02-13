# Car Engine Pet (ComfyUI Plugin)

This repository is a ComfyUI custom node pack for the Car Engine Pet project.

## Install

Clone into your ComfyUI `custom_nodes/` directory:

```bash
cd /path/to/ComfyUI/custom_nodes
git clone git@github.com:veighnsche/car-engine-pet-comfyui.git
```

Restart ComfyUI.

## Development Notes

This repo starts with a minimal node so ComfyUI can import the pack. The intent is
to evolve this into a monolithic "pipeline" node that consumes a rich canvas JSON
payload (and referenced images) and outputs final images plus optional debug
artifacts.

