#!/bin/bash

# Get PRAD_Behavioral_Dynamics folder

git clone --depth 1 https://github.com/scsnl/2024_Mistry_PRAD.git /tmp/2024_Mistry_PRAD
cp -r /tmp/2024_Mistry_PRAD/PRAD_Behavioral_Dynamics .
rm -r /tmp/2024_Mistry_PRAD
