from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from textwrap import dedent


def _netconvert_binary() -> str:
    candidates = []
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        candidates.append(Path(sumo_home) / "bin" / "netconvert")
    found = shutil.which("netconvert")
    if found:
        candidates.append(Path(found))
    for item in candidates:
        if item.exists():
            return str(item)
    raise RuntimeError("Could not find netconvert. Install SUMO or set SUMO_HOME.")


def write_source_xml(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ramp_merge.nod.xml").write_text(dedent("""\
    <nodes>
      <node id="m0" x="0.0" y="0.0" type="priority"/>
      <node id="m1" x="800.0" y="0.0" type="priority"/>
      <node id="m2" x="1200.0" y="0.0" type="priority"/>
      <node id="m3" x="2000.0" y="0.0" type="priority"/>
      <node id="r0" x="560.0" y="-120.0" type="priority"/>
    </nodes>
    """), encoding="utf-8")
    (out_dir / "ramp_merge.edg.xml").write_text(dedent("""\
    <edges>
      <edge id="main_pre" from="m0" to="m1" numLanes="3" speed="33.3" priority="10"/>
      <edge id="merge" from="m1" to="m2" numLanes="4" speed="33.3" priority="10"/>
      <edge id="main_post" from="m2" to="m3" numLanes="3" speed="33.3" priority="10"/>
      <edge id="ramp" from="r0" to="m1" numLanes="1" speed="25.0" priority="5" shape="560.0,-120.0 700.0,-80.0 780.0,-25.0 800.0,-4.8"/>
    </edges>
    """), encoding="utf-8")
    (out_dir / "ramp_merge.con.xml").write_text(dedent("""\
    <connections>
      <connection from="main_pre" to="merge" fromLane="0" toLane="1"/>
      <connection from="main_pre" to="merge" fromLane="1" toLane="2"/>
      <connection from="main_pre" to="merge" fromLane="2" toLane="3"/>
      <connection from="ramp" to="merge" fromLane="0" toLane="0"/>
      <connection from="merge" to="main_post" fromLane="1" toLane="0"/>
      <connection from="merge" to="main_post" fromLane="2" toLane="1"/>
      <connection from="merge" to="main_post" fromLane="3" toLane="2"/>
    </connections>
    """), encoding="utf-8")
    (out_dir / "ramp_merge.rou.xml").write_text(dedent("""\
    <routes>
      <vType id="aggressive" vClass="passenger" carFollowModel="IDM" laneChangeModel="LC2013" color="0,0,255" speedFactor="1.10" minGap="1.5" accel="3.0" decel="5.0" sigma="0.4" length="4.8"/>
      <vType id="conservative" vClass="passenger" carFollowModel="IDM" laneChangeModel="LC2013" color="0,255,0" speedFactor="0.90" minGap="3.0" accel="2.2" decel="4.0" sigma="0.2" length="4.8"/>
      <vType id="normal" vClass="passenger" carFollowModel="IDM" laneChangeModel="LC2013" color="255,255,0" speedFactor="1.00" minGap="2.5" accel="2.6" decel="4.5" sigma="0.5" length="4.8"/>
      <vType id="truck_bus" vClass="truck" carFollowModel="IDM" laneChangeModel="LC2013" color="255,128,0" speedFactor="0.85" minGap="4.0" accel="1.5" decel="3.0" sigma="0.2" length="12.0"/>
      <vType id="ego_cav" vClass="passenger" carFollowModel="IDM" laneChangeModel="LC2013" color="255,0,0" speedFactor="1.0" minGap="2.0" accel="5.0" decel="5.0" sigma="0.0" length="4.8"/>
      <route id="main_route" edges="main_pre merge main_post"/>
      <route id="ego_route" edges="ramp merge main_post"/>
      <flow id="main_aggressive" type="aggressive" route="main_route" begin="0" end="7200" vehsPerHour="360" departLane="random" departSpeed="max" departPos="base"/>
      <flow id="main_conservative" type="conservative" route="main_route" begin="0" end="7200" vehsPerHour="360" departLane="random" departSpeed="max" departPos="base"/>
      <flow id="main_normal" type="normal" route="main_route" begin="0" end="7200" vehsPerHour="900" departLane="random" departSpeed="max" departPos="base"/>
      <flow id="main_truck_bus" type="truck_bus" route="main_route" begin="0" end="7200" vehsPerHour="180" departLane="random" departSpeed="max" departPos="base"/>
    </routes>
    """), encoding="utf-8")
    (out_dir / "ramp_merge.sumocfg").write_text(dedent("""\
    <configuration>
      <input>
        <net-file value="ramp_merge.net.xml"/>
        <route-files value="ramp_merge.rou.xml"/>
      </input>
      <time>
        <begin value="0"/>
        <end value="7200"/>
        <step-length value="0.2"/>
      </time>
      <processing>
        <collision.action value="warn"/>
        <time-to-teleport value="-1"/>
        <lateral-resolution value="0.2"/>
      </processing>
      <report>
        <no-step-log value="true"/>
        <duration-log.disable value="true"/>
      </report>
    </configuration>
    """), encoding="utf-8")


def build_network(out_dir: Path) -> Path:
    write_source_xml(out_dir)
    netconvert = _netconvert_binary()
    net_path = out_dir / "ramp_merge.net.xml"
    cmd = [
        netconvert,
        "--node-files", str(out_dir / "ramp_merge.nod.xml"),
        "--edge-files", str(out_dir / "ramp_merge.edg.xml"),
        "--connection-files", str(out_dir / "ramp_merge.con.xml"),
        "--output-file", str(net_path),
        "--no-turnarounds", "true",
        "--junctions.corner-detail", "5",
    ]
    subprocess.run(cmd, check=True)
    return net_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SC-COP SUMO ramp-merging network.")
    parser.add_argument("--out", type=Path, default=Path("sumo/generated"), help="Output directory")
    args = parser.parse_args()
    path = build_network(args.out)
    print(f"Built SUMO network: {path}")
    print(f"SUMO config: {args.out / 'ramp_merge.sumocfg'}")


if __name__ == "__main__":
    main()
