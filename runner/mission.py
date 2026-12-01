"""Live mission transitions, transfer confirmation and carried localization."""
import numpy as np
from .control import PathFollower


class Mission:
    def __init__(self,plan,config):
        self.plan,self.config = plan,config
        self.state = 'RENDEZVOUS'
        self.followers = {
            role:PathFollower(plan['paths'][role+'_pickup'],config,plan['headings'][role+'_pickup'])
            for role in ('traveler','ferry')}
        self.events = []

    def transition(self,state):
        self.events.append((self.state,state))
        self.state = state

    def confirm_transfer(self):
        """Live transfer is operator-confirmed; no unmeasured ramp motion is assumed."""
        if self.state=='BOARDING':
            self.followers = {'ferry':PathFollower(self.plan['paths']['transport'],self.config,
                                                  self.plan['headings']['transport'])}
            self.transition('TRANSPORT')
        elif self.state=='DISEMBARKING':
            self.followers = {'traveler':PathFollower(self.plan['paths']['traveler_final'],self.config)}
            self.transition('FINAL_WALK')
        else:
            raise ValueError('Transfer confirmation is available only at BOARDING or DISEMBARKING')

    def commands(self,poses,models):
        commands = {'traveler':(0,0),'ferry':(0,0)}
        if self.state in ('BOARDING','DISEMBARKING','COMPLETE','STOPPED'):
            return commands
        for role,follower in self.followers.items():
            commands[role] = follower.command(poses[role],models[role])
        if all(f.done for f in self.followers.values()):
            if self.state=='RENDEZVOUS':
                self.transition('BOARDING')
            elif self.state=='TRANSPORT':
                self.transition('DISEMBARKING')
            elif self.state=='FINAL_WALK':
                self.transition('COMPLETE')
        return commands


def carried_pose(ferry_pose,offset=(0.,0.,0.)):
    x,y,heading = ferry_pose
    forward,left,angle = offset
    return np.array([x+forward*np.cos(heading)-left*np.sin(heading),
                     y+forward*np.sin(heading)+left*np.cos(heading),heading+angle])


def carried_covariance(ferry_pose,covariance,offset=(0.,0.,0.)):
    heading = ferry_pose[2]
    forward,left,_ = offset
    jacobian = np.eye(3)
    jacobian[0,2] = -forward*np.sin(heading)-left*np.cos(heading)
    jacobian[1,2] = forward*np.cos(heading)-left*np.sin(heading)
    return jacobian@covariance@jacobian.T
