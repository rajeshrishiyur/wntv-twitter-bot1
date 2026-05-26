#!/bin/bash

# Change directory to where the script is located
cd "$(dirname "$0")"

# Path to your node installation (adjust if necessary)
# Usually cron doesn't load your user's PATH, so using absolute path to node is safer.
# We will just rely on the environment node for now.

echo "Running daily tweet bot at $(date)" >> bot.log
node index.js post >> bot.log 2>&1
