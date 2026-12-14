#!/usr/bin/env bash
set -euo pipefail

# --- Configuration (override via env vars when invoking) ---
CLIENT_NAME="${CLIENT_NAME:-$(hostname) satellite}"
AUDIO_INPUT_DEVICE="${AUDIO_INPUT_DEVICE:-}"
WAKE_MODEL="${WAKE_MODEL:-hey_jarvis}"
TFLITE_SO="${TFLITE_SO:-$(dirname "$(readlink -f "$0")")/libtensorflowlite_c-core2.so}"
LVA_DIR="/usr/local/linux-voice-assistant"

if [[ $EUID -ne 0 ]]; then
  echo "Run this script as root." >&2
  exit 1
fi

if [[ ! -f "$TFLITE_SO" ]]; then
  echo "Missing precompiled library: $TFLITE_SO" >&2
  exit 1
fi

echo "==> 1. Removing legacy /etc/asound.conf and installing PipeWire + dependencies"
[[ -f /etc/asound.conf ]] && mv /etc/asound.conf /etc/asound.conf.bak

apt update
apt install -y \
  pipewire pipewire-pulse pipewire-alsa wireplumber pulseaudio-utils \
  git python3 python3-venv python3-dev libmpv-dev avahi-utils

echo "==> 2. Creating 'lva' user and enabling lingering"
if ! id -u lva >/dev/null 2>&1; then
  useradd -m -s /bin/bash -G audio lva
else
  usermod -aG audio lva
fi
LVA_UID="$(id -u lva)"
loginctl enable-linger lva

echo "==> 3. Configuring WirePlumber (100% volume, no idle suspend)"
mkdir -p /etc/wireplumber/wireplumber.conf.d

cat << 'EOF' > /etc/wireplumber/wireplumber.conf.d/50-alsa-output.conf
monitor.alsa.rules = [
    {
        matches = [
            { node.name = "~alsa_output.*" }
        ]
        actions = {
            update-props = {
                audio.volume = 1.0
                session.suspend-timeout-seconds = 0
                node.pause-on-idle = false
            }
        }
    }
]
EOF

cat << 'EOF' > /etc/wireplumber/wireplumber.conf.d/51-default-volume.conf
wireplumber.settings = {
    device.routes.default-sink-volume = 1.0
}
EOF

echo "==> 4. Starting PipeWire user services for lva (UID $LVA_UID)"
runuser -u lva -- env XDG_RUNTIME_DIR="/run/user/${LVA_UID}" \
  systemctl --user enable --now pipewire pipewire-pulse wireplumber

echo "==> 5. Routing shairport-sync through PipeWire (if installed)"
if systemctl list-unit-files shairport-sync.service >/dev/null 2>&1; then
  mkdir -p /etc/systemd/system/shairport-sync.service.d
  cat << EOF > /etc/systemd/system/shairport-sync.service.d/override.conf
[Unit]
After=user@${LVA_UID}.service

[Service]
User=lva
Group=audio
Environment="XDG_RUNTIME_DIR=/run/user/${LVA_UID}"
EOF
  if [[ -f /etc/shairport-sync.conf ]]; then
    sed -i 's/output_device = "airplay_duck";/output_device = "default";/' /etc/shairport-sync.conf
  fi
fi

echo "==> 6. Installing linux-voice-assistant and patching for Core 2 Duo"
if [[ ! -d "$LVA_DIR" ]]; then
  git clone https://github.com/OHF-Voice/linux-voice-assistant.git "$LVA_DIR"
fi
chown -R lva:lva "$LVA_DIR"

runuser -u lva -- bash -c "cd '$LVA_DIR' && ./script/setup"
runuser -u lva -- "$LVA_DIR/.venv/bin/pip" install "numpy<2.4.0"

echo "==> 7. Swapping in Core 2 Duo libtensorflowlite_c.so"
while IFS= read -r lib; do
  cp "$lib" "${lib}.bak"
  cp "$TFLITE_SO" "$lib"
  chown lva:lva "$lib"
done < <(find "$LVA_DIR/.venv" -name "libtensorflowlite_c.so")

echo "==> 8. Creating systemd service"
INPUT_LINE=""
if [[ -n "$AUDIO_INPUT_DEVICE" ]]; then
  INPUT_LINE="Environment=AUDIO_INPUT_DEVICE=\"${AUDIO_INPUT_DEVICE}\""
fi

cat << EOF > /etc/systemd/system/linux-voice-assistant.service
[Unit]
Description=Linux Voice Assistant (${CLIENT_NAME})
After=network-online.target user@${LVA_UID}.service
Wants=network-online.target

[Service]
Type=simple
User=lva
Group=audio
WorkingDirectory=${LVA_DIR}
Environment=PATH=${LVA_DIR}/.venv/bin:/usr/bin:/bin
Environment=XDG_RUNTIME_DIR=/run/user/${LVA_UID}
Environment=PULSE_SERVER=/run/user/${LVA_UID}/pulse/native
Environment=PREFERENCES_FILE=${LVA_DIR}/preferences.json
Environment=CLIENT_NAME="${CLIENT_NAME}"
${INPUT_LINE}
Environment=AUDIO_OUTPUT_DEVICE="pulse"
Environment=WAKE_MODEL="${WAKE_MODEL}"
Environment=MIC_NOISE_SUPPRESSION="2"
Environment=MIC_AUTO_GAIN="10"
Environment=ENABLE_SENDSPIN_BRIDGE="0"
Environment=ENABLE_ZEROCONF="1"
ExecStart=${LVA_DIR}/docker-entrypoint.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now linux-voice-assistant.service
systemctl list-unit-files shairport-sync.service >/dev/null 2>&1 && systemctl restart shairport-sync

echo ""
echo "Done! Check status with: journalctl -u linux-voice-assistant.service -f"
if [[ -z "$AUDIO_INPUT_DEVICE" ]]; then
  echo "Note: AUDIO_INPUT_DEVICE was not set (using PipeWire default source)."
  echo "To list mics: runuser -u lva -- env XDG_RUNTIME_DIR=/run/user/${LVA_UID} ${LVA_DIR}/.venv/bin/python3 -m linux_voice_assistant --list-input-devices"
fi