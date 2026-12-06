"""Cooperative Thymio mission. Positions: cm; headings: anticlockwise degrees.

Run python main.py from Repo, or import run and step in the report notebook.
"""
import time

from project.runtime import ProjectSession, load_config, parse_arguments


def step(mission, telemetry, now):
    """Execute the current state's action, then test its completion condition."""
    phase = mission.phase
    commands = mission.stop_commands()
    if phase in ('CONNECTING', 'PAUSED', 'DONE'):
        return commands
    if mission.motion.mission_replan_requested:
        mission.replan_remaining(now)
        return commands

    if phase == 'RENDEZVOUS':
        commands = mission.follow_pickup_paths(telemetry, now)
        if mission.both_robots_arrived():
            mission.enter('DOCK_PICKUP', now)

    elif phase == 'DOCK_PICKUP':
        mission.dock_ferry(telemetry, now)
        if mission.docking_finished(telemetry):
            mission.enter('BOARDING', now)

    elif phase == 'BOARDING':
        commands = mission.board_passenger(now)
        if mission.passenger_aboard(now):
            mission.enter('TRANSPORT', now)

    elif phase == 'TRANSPORT':
        commands = mission.follow_crossing_path(telemetry, now)
        if mission.ferry_arrived():
            mission.enter('DOCK_DROPOFF', now)

    elif phase == 'DOCK_DROPOFF':
        mission.dock_ferry(telemetry, now)
        if mission.docking_finished(telemetry):
            mission.enter('UNBOARDING', now)

    elif phase == 'UNBOARDING':
        commands = mission.unboard_passenger(now)
        if mission.passenger_on_land():
            mission.enter('FINAL_WALK', now)

    elif phase == 'FINAL_WALK':
        commands = mission.follow_pizza_path(telemetry, now)
        if mission.pizza_reached():
            mission.enter('DONE', now)

    # Never send an old state's movement command after changing state.
    return mission.stop_commands() if mission.phase != phase else commands


def run(config, image_path=None, plan_only=False, sample=False, show_window=True):
    """Observe and plan, then repeatedly estimate, control, display and record."""
    with ProjectSession(config, image_path, plan_only, show_window) as project:
        project.prepare_map(sample_colour=sample)
        if project.plan_only:
            return project.show_plan()
        project.connect_robots()

        while project.running:
            now = time.monotonic()
            camera, telemetry = project.read_sensors()
            project.update_localization(camera, telemetry, now)
            project.show_interface(camera, telemetry, now)
            action = project.read_controls(telemetry)

            if action == 'quit':
                break
            elif action == 'stop':
                project.stop()
            elif action == 'restart':
                project.request_restart()

            if project.restart_requested:
                project.restart_when_stopped()
            elif not project.paused and project.ready_to_run(telemetry, now):
                project.check_robot_status(telemetry, now)
                if not project.recover_kidnapping(telemetry, now):
                    commands = step(project.mission, telemetry, now)
                    project.robots.command(commands)

            project.record_video_and_log(now)
            project.wait_next_cycle(now)

    return project.mission


def main():
    args = parse_arguments()
    run(load_config(args.config, args.camera), image_path=args.image,
        plan_only=args.plan_only, sample=args.sample, show_window=not args.no_window)


if __name__ == '__main__':
    main()
