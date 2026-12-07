#!/bin/sh
# usage: job.sh SCENARIO POLICY ITE MIN MAX STEP TAG   (EXTRA env = extra JVM options)
cd ..
S=$1; P=$2; I=$3; TAG=$7
C=./cfg_${TAG}_${P}_${I}.properties
sed -e "s/^min_number_of_mobile_devices=.*/min_number_of_mobile_devices=$4/" -e "s/^max_number_of_mobile_devices=.*/max_number_of_mobile_devices=$5/" -e "s/^mobile_device_counter_size=.*/mobile_device_counter_size=$6/" -e "s/^orchestrator_policies=.*/orchestrator_policies=$P/" -e "s/^simulation_scenarios=.*/simulation_scenarios=$S/" -e "s/^file_log_enabled=.*/file_log_enabled=false/" scripts/tutorial3/config/default_config.properties > $C
java -Xmx1500m $EXTRA -Dsionna.dir=scripts/tutorial3/sionna -Decs.iteration=$I -cp "bin:lib/*" edu.boun.edgecloudsim.applications.tutorial3.MainApp $C scripts/tutorial3/config/edge_devices.xml scripts/tutorial3/config/applications.xml /tmp/out2_${TAG}_${P}_${I} $I > ./log_${TAG}_${S}_${P}_${I}.txt 2>&1
echo "$(date +%T) done $TAG $P $I" >> ./progress.txt
