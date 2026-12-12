# GLM sandbox workspace

New GLM-5.3 chats start in a Linux container with this folder mounted at
`/workspace`. Files created here remain on your Mac after the chat ends. Put
files you want the model to work with in this folder.

File operations and commands run without approval prompts inside the container.
Your home directory, Downloads, credentials, and Docker socket are not mounted.
Commands have no network access; the separate `web_fetch` and `web_search` tools
can still retrieve public pages. Python and basic Linux shell tools are included.
The container is removed on chat exit, so files outside `/workspace` are temporary.

Type `/permissions` in chat to see the current mode. `/permissions full` gives
the model your normal Mac account's filesystem and command access without
approval prompts. `/permissions sandbox` returns to the container. These commands
must be typed by you; model text cannot change the mode.
