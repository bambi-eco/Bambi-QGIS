# -*- coding: utf-8 -*-
"""Small Qt helpers shared by the plugin's dialogs."""

from qgis.PyQt.QtGui import QCursor
from qgis.PyQt.QtCore import QEvent, QObject, QSize, Qt, QTimer, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QApplication, QGroupBox, QSizePolicy, QStackedWidget, QTabWidget,
    QToolButton, QVBoxLayout, QWidget,
)


def fit_to_screen(widget, width: int, height: int):
    """Resize *widget* to its preferred size, capped to the screen it opens on.

    Dialogs whose preferred size was chosen on a large monitor otherwise open
    taller than a laptop screen, with their buttons below the desktop edge.
    Widgets that must survive the cap need their content in a QScrollArea -
    resize() cannot shrink a window below its layout's minimum height.
    """
    screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
    if screen is None:
        widget.resize(width, height)
        return

    avail = screen.availableGeometry()
    # Leave room for the window frame, which resize() does not include.
    max_w = max(640, avail.width() - 40)
    max_h = max(480, avail.height() - 80)
    widget.resize(min(width, max_w), min(height, max_h))

    frame = widget.frameGeometry()
    frame.moveCenter(avail.center())
    widget.move(max(avail.left(), frame.left()), max(avail.top(), frame.top()))


def mouse_xy(event):
    """``(x, y)`` of a mouse event, in whole pixels of the widget it went to.

    Qt 6 has no ``QMouseEvent.x()`` / ``.y()`` (nor ``globalPos()``,
    ``localPos()``): the position is ``position()``, a point with fractions.
    Qt 5 has no ``position()``. This is the one place that knows.
    """
    position = getattr(event, "position", None)
    point = position().toPoint() if callable(position) else event.pos()
    return point.x(), point.y()


#: Scope the plugin's settings live under in a QGIS project file.
PLUGIN_SCOPE = "BambiWildlifeDetection"

#: Project entries holding the alfspy engine and ray-caster choice.  They sit
#: in the QGIS project rather than in a flight's ``project.gpkg``: the choice
#: describes how *this machine* renders, not what a flight contains, and a
#: flight folder is shared between people whose installs differ.
_ALFS_ENGINE_ENTRY = "Processing/AlfsEngine"
_ALFS_RAYCASTER_ENTRY = "Processing/AlfsRaycaster"

#: The Hugging Face token, in the user's QGIS settings - never in a project
#: file, which gets shared. One key serves the Classification tab and the
#: Segmentation tool: both download gated Meta models with it.
HF_TOKEN_SETTING = f"{PLUGIN_SCOPE}/classification/hfToken"


def read_hf_token() -> str:
    """The stored token, or ``""`` (the environment / ``hf auth login`` are
    consulted at run time by ``core.hf_access.resolve_token``)."""
    from qgis.core import QgsSettings
    return QgsSettings().value(HF_TOKEN_SETTING, "", type=str) or ""


def write_hf_token(token: str) -> None:
    from qgis.core import QgsSettings
    QgsSettings().setValue(HF_TOKEN_SETTING, (token or "").strip())


def read_alfs_selection():
    """The project's ``(engine, raycaster)``, falling back to the defaults.

    Reads through :mod:`core.alfs_runtime`, so a value written by a newer
    plugin - or edited by hand into something unknown - loads as the default
    rather than reaching alfspy and failing there.
    """
    from .core import alfs_runtime

    try:
        from qgis.core import QgsProject
        project = QgsProject.instance()
        engine, _ok = project.readEntry(PLUGIN_SCOPE, _ALFS_ENGINE_ENTRY, "")
        raycaster, _ok = project.readEntry(
            PLUGIN_SCOPE, _ALFS_RAYCASTER_ENTRY, "")
    except Exception:
        engine = raycaster = ""
    return (alfs_runtime.resolve_engine(engine),
            alfs_runtime.resolve_raycaster(raycaster))


def write_alfs_selection(engine, raycaster):
    """Store ``(engine, raycaster)`` in the QGIS project.

    Written as soon as the dropdown changes rather than on the next save: the
    dependency manager is a separate window, and a selection that had to be
    confirmed somewhere else before it counted would be a trap.
    """
    from .core import alfs_runtime
    from qgis.core import QgsProject

    project = QgsProject.instance()
    project.writeEntry(PLUGIN_SCOPE, _ALFS_ENGINE_ENTRY,
                       alfs_runtime.resolve_engine(engine))
    project.writeEntry(PLUGIN_SCOPE, _ALFS_RAYCASTER_ENTRY,
                       alfs_runtime.resolve_raycaster(raycaster))
    project.setDirty(True)


class CollapsibleGroupBox(QGroupBox):
    """A group that can be folded away under its heading.

    The heading is a button with an arrow; a click on it shows or hides
    what the group holds. For parts of a form that not everybody needs:
    folded, they say "there is more here if you want it" instead of asking
    to be filled in.

    What the group holds goes into :attr:`body`::

        box = CollapsibleGroupBox("Thermal Video Inputs", collapsed=True)
        form = QFormLayout(box.body)

    The heading can carry a short note after the title (:meth:`set_note`),
    so that a folded group still says what is in it.
    """

    #: the group was folded (True) or unfolded (False)
    collapsedChanged = pyqtSignal(bool)

    def __init__(self, title: str = "", parent=None, collapsed: bool = False):
        super().__init__(parent)
        self._title = title
        self._note = ""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 6)
        outer.setSpacing(4)
        self.header = QToolButton()
        self.header.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setAutoRaise(True)
        self.header.setCheckable(True)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding,
                                  QSizePolicy.Policy.Fixed)
        self.header.setStyleSheet(
            "QToolButton { border: none; font-weight: bold; "
            "text-align: left; padding: 2px; }")
        self.header.setToolTip("Click to show or hide")
        self.header.toggled.connect(self._on_toggled)
        outer.addWidget(self.header)
        #: put the group's layout on this
        self.body = QWidget()
        outer.addWidget(self.body)
        self._update_header()
        self.setCollapsed(collapsed)

    def title(self) -> str:
        return self._title

    def setTitle(self, title: str) -> None:
        self._title = title
        self._update_header()

    def note(self) -> str:
        return self._note

    def set_note(self, note: str) -> None:
        """A few words after the title - what the group holds, or that it
        is optional."""
        self._note = note or ""
        self._update_header()

    def _update_header(self) -> None:
        self.header.setText(
            f"{self._title}  -  {self._note}" if self._note else self._title)

    def isCollapsed(self) -> bool:
        return not self.header.isChecked()

    def setCollapsed(self, collapsed: bool) -> None:
        if self.header.isChecked() == (not collapsed):
            self._apply(collapsed)          # the first time: no signal yet
            return
        self.header.setChecked(not collapsed)

    def _on_toggled(self, expanded: bool) -> None:
        self._apply(not expanded)
        self.collapsedChanged.emit(not expanded)

    def _apply(self, collapsed: bool) -> None:
        self.header.setArrowType(Qt.ArrowType.RightArrow if collapsed
                                 else Qt.ArrowType.DownArrow)
        self.body.setVisible(not collapsed)
        self.updateGeometry()


class FitTabWidget(QTabWidget):
    """A tab widget as tall as the page it is showing.

    A plain ``QTabWidget`` asks for the height of its *tallest* page whatever
    page is in front, so inside a scroll area every short tab is followed by
    the empty space of the longest one - on the dock, a long scroll past
    nothing to reach the log. This one asks for the height of the current
    page only and says so again whenever that changes: when another tab is
    chosen, and when the page itself grows or shrinks (a nested tab widget
    switching its own page, a section being shown or hidden).

    The width stays that of the widest page, so the dock does not change
    its width while clicking through the tabs.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.currentChanged.connect(self._refit)

    def _refit(self, _index: int = 0) -> None:
        self.updateGeometry()

    def _fitted(self, full: QSize, page_hint, stack_hint) -> QSize:
        """*full* (the hint for the tallest page) cut down to the current
        page: everything around the pages - tab bar, frame - is kept."""
        page = self.currentWidget()
        stack = self.findChild(QStackedWidget)
        if page is None or stack is None:
            return full
        around = full.height() - stack_hint(stack).height()
        # A page without a layout has no hint of its own, only a minimum.
        height = max(page_hint(page).height(), page.minimumHeight())
        return QSize(full.width(), height + max(0, around))

    def sizeHint(self) -> QSize:
        return self._fitted(super().sizeHint(),
                            lambda w: w.sizeHint(), lambda w: w.sizeHint())

    def minimumSizeHint(self) -> QSize:
        return self._fitted(super().minimumSizeHint(),
                            lambda w: w.minimumSizeHint(),
                            lambda w: w.minimumSizeHint())

    def hasHeightForWidth(self) -> bool:
        page = self.currentWidget()
        return page is not None and page.hasHeightForWidth()

    def heightForWidth(self, width: int) -> int:
        """Height for *width* of the current page alone. The inherited
        answer is again the tallest page's, and it is the one a scroll area
        goes by when the pages hold word-wrapped text."""
        page = self.currentWidget()
        stack = self.findChild(QStackedWidget)
        if page is None or stack is None or not page.hasHeightForWidth():
            return self.sizeHint().height()
        full = super().sizeHint()
        stack_hint = stack.sizeHint()
        around = max(0, full.height() - stack_hint.height())
        beside = max(0, full.width() - stack_hint.width())
        return page.heightForWidth(max(0, width - beside)) + around

    def event(self, event) -> bool:
        handled = super().event(event)
        # A page whose own size changed tells its tab widget with a layout
        # request, and a QTabWidget keeps that to itself; pass it on, or
        # the layouts above would go on using the old height.
        if event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return handled


# ---------------------------------------------------------------------------
# What went wrong quietly, where it can be read
# ---------------------------------------------------------------------------

#: The tab of QGIS' Log Messages panel the plugin writes to.
LOG_TAB = "BAMBI"


class _Notes(QObject):
    """Carries a note from whichever thread it was made in to the GUI's."""

    said = pyqtSignal(str, bool)            # text, is a problem


_notes = None
_notes_handler = None


def show_notes_in_qgis(also=None) -> None:
    """Show what ``core.quiet`` notes - errors the plugin survives - in
    QGIS' *Log Messages* panel, tab :data:`LOG_TAB`: problems as warnings,
    the rest as information.

    :param also: ``also(text)`` is called for every problem as well - the
        main panel's own log
    """
    import logging

    from .core import quiet

    global _notes, _notes_handler
    hide_notes_from_qgis()
    _notes = _Notes()

    def to_the_log(text: str, is_problem: bool) -> None:
        from qgis.core import Qgis, QgsMessageLog

        level = Qgis.MessageLevel.Warning if is_problem \
            else Qgis.MessageLevel.Info
        QgsMessageLog.logMessage(text, LOG_TAB, level)
        if is_problem and also is not None:
            also(text)

    _notes.said.connect(to_the_log)

    class Handler(logging.Handler):
        def emit(self, record):
            try:
                _notes.said.emit(record.getMessage(),
                                 record.levelno >= logging.WARNING)
            except (RuntimeError, AttributeError):  # nosec B110
                pass        # QGIS is closing: nowhere left to say it

    _notes_handler = Handler(level=logging.DEBUG)
    logger = logging.getLogger(quiet.LOGGER_NAME)
    logger.addHandler(_notes_handler)
    if logger.level == logging.NOTSET or logger.level > logging.DEBUG:
        logger.setLevel(logging.DEBUG)


def hide_notes_from_qgis() -> None:
    """Undo :func:`show_notes_in_qgis` (the plugin is unloaded)."""
    import logging

    from .core import quiet

    global _notes, _notes_handler
    if _notes_handler is not None:
        logging.getLogger(quiet.LOGGER_NAME).removeHandler(_notes_handler)
    _notes_handler = None
    _notes = None


# ---------------------------------------------------------------------------
# One way out of a dialog
# ---------------------------------------------------------------------------

class ClosesOnce:
    """For a ``QDialog``: one place to ask before it closes, and one place to
    tidy up afterwards - whichever way it is closed.

    A dialog goes away in several ways, and only one of them is a close
    event: the window's close button. Escape calls ``reject()``, a dialog's
    own Close or OK button calls ``reject()`` or ``accept()``, code calls
    ``done()``. The tools did their tidying up in ``closeEvent`` - so a
    viewer closed with Escape was hidden with its worker threads running,
    its files open and everything it had loaded still in memory, and since
    the plugin lets go of a tool when it is finished, opening the tool again
    made a second one next to it.

    All of those ways end in ``done()``, and the close event of a dialog
    on screen gets there through ``reject()``. So, listed first among the
    bases
    (``class Tool(ClosesOnce, QDialog)``), this offers:

    * :meth:`_before_closing` - may the dialog close? Asked for the close
      button and for ``reject()``; ``False`` keeps it open. For unsaved
      work, a run in progress.
    * :meth:`_when_closed` - called once per time the dialog is closed, for
      workers, files, settings.
    """

    _closed_once = False

    def _before_closing(self) -> bool:
        return True

    def _when_closed(self) -> None:
        pass

    def reject(self):
        # also the close button: QDialog's close event rejects, and stays
        # open - ignoring the event - when that did not hide the dialog
        if not self._before_closing():
            return
        super().reject()

    def done(self, result):
        self._tidy_up()
        super().done(result)

    def closeEvent(self, event):
        # A dialog that is not on screen is not rejected by its close
        # event. One that was never shown is asked and tidied up here: what
        # it started still has to end. One that was closed before has had
        # both.
        if not self.isVisible() and not self._closed_once:
            if not self._before_closing():
                event.ignore()
                return
            self._tidy_up()
        super().closeEvent(event)

    def showEvent(self, event):
        self._closed_once = False       # shown again: closed again later
        super().showEvent(event)

    def _tidy_up(self) -> None:
        if self._closed_once:
            return
        self._closed_once = True
        try:
            self._when_closed()
        except Exception:  # noqa: BLE001 - it has to close all the same
            import traceback
            traceback.print_exc()


def forget_when_finished(owner, attribute: str) -> None:
    """Have the dialog held in ``owner.<attribute>`` deleted when it has
    finished, and the attribute emptied.

    Emptying the attribute alone - what the plugin did - let go of the
    Python object, not of the dialog: a child of the QGIS window lives as
    long as that window does. Every tool that had been opened and closed
    stayed, hidden, with all it had loaded, and opening it again put a new
    one next to it.
    """
    dialog = getattr(owner, attribute)

    def let_go(_result=None):
        if getattr(owner, attribute, None) is dialog:
            setattr(owner, attribute, None)
        dialog.deleteLater()

    dialog.finished.connect(let_go)


# ---------------------------------------------------------------------------
# Threads that outlive what started them
# ---------------------------------------------------------------------------

class _ThreadKeeper(QObject):
    """Holds on to threads that are still running, until they are not."""

    def __init__(self):
        super().__init__()
        self._held = []

    def keep(self, thread, companions) -> None:
        self._held.append((thread,) + tuple(companions))
        # Queued: handled here, in the thread this object lives in, once
        # the other thread has really ended - never from inside it.
        thread.finished.connect(self._release,
                                Qt.ConnectionType.QueuedConnection)
        # A thread that was only waiting for work may have ended between
        # being asked to stop and the line above. Its "finished" is over
        # then, and nothing would ever say again that it can be let go of:
        # look once more, when this call has returned.
        QTimer.singleShot(0, self._release)

    def _release(self) -> None:
        still = []
        for entry in self._held:
            try:
                if entry[0].isRunning():
                    still.append(entry)
                else:
                    entry[0].wait()
            except RuntimeError:
                pass        # deleted on the Qt side already: nothing to hold
        self._held = still

    def held(self) -> int:
        return len(self._held)


_thread_keeper = None


def let_thread_finish(thread, *companions, wait_ms: int = 0) -> bool:
    """Stop caring about a ``QThread`` without destroying it while it runs.

    Qt aborts the whole process when a thread object is destroyed while its
    thread is still running ("QThread: Destroyed while thread is still
    running") - and dropping the last Python reference destroys it, as does
    deleting the window it belongs to. The plugin's tools used to wait a few
    seconds and then let go: closing a window, cancelling a calibration or
    unloading the plugin during work that cannot be interrupted (a 3D
    reconstruction, a model loading, a mesh being read) took QGIS down.

    The thread is asked to stop, waited for *wait_ms*, and if it is still
    running after that it is taken out of its parent and kept alive here
    until it has ended by itself. Its results go nowhere: the caller has
    disconnected, or is gone.

    :param companions: objects the thread works on and which must live as
        long as it does - a worker moved onto it
    :return: True when the thread has ended, False when it was kept
    """
    global _thread_keeper

    if thread is None:
        return True
    try:
        if not thread.isRunning():
            return True
        thread.quit()
        if wait_ms and thread.wait(int(wait_ms)):
            return True
        thread.setParent(None)
    except RuntimeError:
        return True         # the Qt object is gone, and with it the thread
    if _thread_keeper is None:
        _thread_keeper = _ThreadKeeper()
    _thread_keeper.keep(thread, companions)
    return False
