"""Runtime network boundary: allow loopback only; setup/download is separate."""
import ipaddress
import socket
import logging

blocked_hosts=[]
_installed=False


def loopback(host):
    if isinstance(host,bytes): host=host.decode('ascii')
    if str(host).lower().rstrip('.')=='localhost': return True
    try: return ipaddress.ip_address(host).is_loopback
    except ValueError: return False


def block_external_network():
    global _installed
    if _installed: return
    original_connect=socket.socket.connect
    original_connect_ex=socket.socket.connect_ex
    original_lookup=socket.getaddrinfo
    def check(host):
        if not loopback(host):
            if str(host) not in blocked_hosts:
                logging.getLogger(__name__).warning('Blocked external connection to %s',host)
            blocked_hosts.append(str(host))
            raise OSError('Offline mode: external network access is disabled')
    def connect(sock,address):
        if isinstance(address,tuple): check(address[0])
        return original_connect(sock,address)
    def connect_ex(sock,address):
        if isinstance(address,tuple): check(address[0])
        return original_connect_ex(sock,address)
    def lookup(host,*args,**kwargs):
        if host is not None: check(host)
        return original_lookup(host,*args,**kwargs)
    socket.socket.connect=connect
    socket.socket.connect_ex=connect_ex
    socket.getaddrinfo=lookup
    _installed=True
