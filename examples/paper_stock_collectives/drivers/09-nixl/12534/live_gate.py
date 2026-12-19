"""Controlled producer-owned authorization; shared-file RPC, NOT production security."""
import json
import os
from pathlib import Path
import threading
import time
import uuid

class Gate:
    def __init__(self,clock=time.monotonic_ns):
        self.clock=clock;self.state='FREE';self.ticket=None;self.sender=None;self.notified=False;self.events=[]
    def issue(self,ticket,ttl_ns):
        if self.state!='FREE' or ttl_ns<=0:raise ValueError('not free/invalid ttl')
        self.ticket=dict(ticket);self.expiry=self.clock()+ttl_ns;self.state='LEASED';self.notified=False
        self.events.append(dict(kind='issue',ticket=self.ticket,expiry=self.expiry))
    def authorize(self,ticket,sender):
        if self.state!='LEASED' or ticket!=self.ticket or self.clock()>=self.expiry or not sender:raise ValueError('identity/state/expiry')
        self.sender=sender;self.state='IN_FLIGHT';self.events.append(dict(kind='authorize',sender=sender,ticket=ticket))
    def notification(self,sender,message):
        if self.state not in ('IN_FLIGHT','WAIT_NOTIFICATION') or sender!=self.sender or message.hex()!=self.ticket['notification_hex'] or self.notified:raise ValueError('notification identity/state')
        self.notified=True;self.events.append(dict(kind='actual_notification',sender=sender,notification_hex=message.hex()));self.release()
    def done(self,ticket,sender):
        if self.state!='IN_FLIGHT' or ticket!=self.ticket or sender!=self.sender:raise ValueError('DONE identity/state')
        self.state='WAIT_NOTIFICATION';self.events.append(dict(kind='consumer_DONE',ticket=ticket,sender=sender));self.release()
    def release(self):
        if self.state=='WAIT_NOTIFICATION' and self.notified:self.state='FREE';self.events.append(dict(kind='free_after_DONE_and_notification'))

def atomic(path,obj):
    path=Path(path);temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex);temp.write_text(json.dumps(obj));temp.rename(path)

def rpc(root,action,**fields):
    root=Path(root);key=uuid.uuid4().hex
    atomic(root/(key+'.request'),dict(action=action,**fields))
    deadline=time.monotonic()+30;response=root/(key+'.response')
    while not response.exists():
        if time.monotonic()>deadline:raise TimeoutError('producer gate RPC')
        time.sleep(.01)
    value=json.loads(response.read_text())
    if not value['ok']:raise ValueError(value['error'])
    return value

class Server:
    def __init__(self,root,ticket):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.lock=threading.Lock();self.gate=Gate();self.gate.issue(ticket,600_000_000_000)
        self.seen=set();self.save();threading.Thread(target=self.loop,daemon=True).start()
    def save(self):atomic(self.root/'state.json',dict(state=self.gate.state,events=self.gate.events,producer_pid=os.getpid()))
    def loop(self):
        while True:
            for path in sorted(self.root.glob('*.request')):
                if path.name in self.seen:continue
                self.seen.add(path.name)
                with self.lock:
                    obj=json.loads(path.read_text())
                    try:
                        if obj['action']=='authorize':self.gate.authorize(obj['ticket'],obj['sender'])
                        elif obj['action']=='done':self.gate.done(obj['ticket'],obj['sender'])
                        else:raise ValueError('unsupported action')
                        result=dict(ok=True,state=self.gate.state)
                    except ValueError as e:
                        self.gate.events.append(dict(kind='reject',action=obj['action'],reason=str(e),ticket=obj.get('ticket')));result=dict(ok=False,error=str(e))
                    self.save();atomic(path.with_suffix('.response'),result)
            time.sleep(.01)
    def notification(self,sender,message):
        with self.lock:self.gate.notification(sender,message);self.save()
