# -*- coding: utf-8 -*-
"""Minimal ``qgis`` package stub for running plugin code without QGIS.

The plugin modules only need ``qgis.PyQt.QtCore`` (Qt base classes) at import
time; all heavier QGIS APIs are imported lazily inside functions. Installing
this stub into ``sys.modules`` before any plugin import makes the pure-logic
code paths usable in any plain Python environment.
"""
import sys
import types


def install_qgis_stubs():
    """Install the stub unless real QGIS (or a previous stub) is available."""
    try:
        import qgis.PyQt.QtCore  # noqa: F401
        return
    except ImportError:
        pass

    class _BoundSignal:
        """A signal of one object: ``emit`` calls what was connected, at
        once and in the order of connecting (a direct connection)."""

        def __init__(self):
            self._slots = []

        def connect(self, slot=None, *args, **kwargs):
            if callable(slot):
                self._slots.append(slot)

        def disconnect(self, slot=None, *args, **kwargs):
            if slot is None:
                self._slots.clear()
            elif slot in self._slots:
                self._slots.remove(slot)

        def emit(self, *args, **kwargs):
            for slot in list(self._slots):
                slot(*args)

    class _Signal:
        """Class-level ``pyqtSignal``: like Qt's, it is bound per object, so
        what is connected to one worker does not hear another. A non-data
        descriptor - assigning to the instance attribute (a SignalRecorder)
        still shadows it."""

        def __init__(self):
            self._name = None
            self._unbound = _BoundSignal()

        def __set_name__(self, owner, name):
            self._name = name

        def __get__(self, obj, objtype=None):
            if obj is None or self._name is None:
                return self._unbound
            try:
                return obj.__dict__.setdefault(self._name, _BoundSignal())
            except AttributeError:      # no __dict__ (slots)
                return self._unbound

        # Used as a plain object (not a class attribute) it is its own signal.
        def connect(self, *args, **kwargs):
            self._unbound.connect(*args, **kwargs)

        def disconnect(self, *args, **kwargs):
            self._unbound.disconnect(*args, **kwargs)

        def emit(self, *args, **kwargs):
            self._unbound.emit(*args, **kwargs)

    def pyqtSignal(*args, **kwargs):  # noqa: N802 - mimics PyQt naming
        return _Signal()

    def pyqtSlot(*args, **kwargs):  # noqa: N802 - mimics PyQt naming
        def decorator(func):
            return func
        return decorator

    class QObject:
        def __init__(self, parent=None):
            self._parent = parent

    class QThread(QObject):
        def start(self, *args, **kwargs):
            pass

        def quit(self):
            pass

        def wait(self, *args, **kwargs):
            return True

        def isRunning(self):  # noqa: N802 - mimics Qt naming
            return False

        def run(self):
            pass

    qgis_pkg = types.ModuleType("qgis")
    qgis_pkg.__path__ = []  # mark as package
    pyqt = types.ModuleType("qgis.PyQt")
    pyqt.__path__ = []
    qtcore = types.ModuleType("qgis.PyQt.QtCore")
    qtcore.QObject = QObject
    qtcore.QThread = QThread
    qtcore.pyqtSignal = pyqtSignal
    qtcore.pyqtSlot = pyqtSlot
    # ``qgis.core`` is imported lazily inside try/except blocks in the plugin;
    # an empty module makes those imports fail cleanly (attribute import
    # error) so the code takes its documented non-QGIS fallback path.
    qgis_core = types.ModuleType("qgis.core")

    qgis_pkg.PyQt = pyqt
    pyqt.QtCore = qtcore
    qgis_pkg.core = qgis_core

    sys.modules["qgis"] = qgis_pkg
    sys.modules["qgis.PyQt"] = pyqt
    sys.modules["qgis.PyQt.QtCore"] = qtcore
    sys.modules["qgis.core"] = qgis_core
