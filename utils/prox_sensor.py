"""Read horizontal proximity sensors without uploading or running a robot program.

From Repo: python utils/prox_sensor.py --robot TP451 --sensors rear
Use --sensors front or all (default). Ctrl+C stops reading; motors are not commanded.
"""
import argparse
import json
from pathlib import Path
import time


PROJECT_DIR = Path(__file__).resolve().parents[1]
SENSOR_NAMES = ('Left[0]', 'Mid-left[1]', 'Centre[2]', 'Mid-right[3]',
                'Right[4]', 'Rear-left[5]', 'Rear-right[6]')
SENSOR_GROUPS = {'front': range(5), 'rear': range(5, 7), 'all': range(7)}


async def print_proximity(robot_name, robot_id, sensors='all', period=.1):
    from tdmclient import ClientAsync

    with ClientAsync() as client:
        print(f'Connecting to {robot_name} ({robot_id})...', flush=True)
        node = await client.wait_for_node(timeout=8, node_id=robot_id)
        if node is None:
            raise RuntimeError('Robot not found. Check TDM and the selected robot name.')
        result = await node.watch(variables=True)
        if result is not None:
            raise RuntimeError(f'Cannot watch sensor values: {result}')
        try:
            deadline = time.monotonic()+5
            while 'prox.horizontal' not in node.var:
                if time.monotonic() > deadline:
                    raise RuntimeError('No proximity measurements received.')
                await client.sleep(.02)
            indices = SENSOR_GROUPS[sensors]
            print('Connected. Raw readings; Ctrl+C stops reading.', flush=True)
            print(' Time [s] ' + ' '.join(f'{SENSOR_NAMES[i]:>13}' for i in indices), flush=True)
            started = time.monotonic()
            while True:
                await client.sleep(period)
                readings = node['prox.horizontal']
                values = ' '.join(f'{int(readings[i]):13d}' for i in indices)
                print(f'{time.monotonic()-started:9.1f} {values}', flush=True)
        finally:
            await node.unwatch(variables=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT_DIR/'navigation/config.json')
    parser.add_argument('--robot', help='Friendly name in navigation/thymios.json; defaults to the ferry')
    parser.add_argument('--sensors', choices=SENSOR_GROUPS, default='all')
    parser.add_argument('--period', type=float, default=.1, help='Print interval in seconds')
    args = parser.parse_args(argv)
    if not 0 < args.period < float('inf'):
        parser.error('--period must be positive and finite')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    registry = json.loads((PROJECT_DIR/config['robot_registry']).read_text(encoding='utf-8'))
    name = args.robot or config['robots']['ferry']['name']
    if name not in registry:
        parser.error(f'Unknown robot {name!r}; choose from {list(registry)}')
    from tdmclient import ClientAsync
    try:
        ClientAsync.run_async_program(lambda: print_proximity(
            name, registry[name]['id'], args.sensors, args.period))
    except KeyboardInterrupt:
        print('\nSensor reading stopped.')


if __name__ == '__main__':
    main()
