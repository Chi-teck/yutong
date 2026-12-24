"""The YUTONG letters below the rear window, the round logo, and the badges C12 PRO and YUTONG on the engine cover."""
from body import cover
from front_signs import logo
from letters import badge, write
from lines import END
from panels import rear_panel


def build():
    write('rear_yutong', 'YUTONG', 13.931, 2 * END - 13.931, 2.5395, .0625, lambda x, t: rear_panel(END - abs(END - x), t))
    logo('rear_logo', END, 2.282, .076, .054, rear_panel)
    badge('badge_c12pro', 'C12PRO', 13.561, .9035, cover)
    badge('badge_yutong', 'yutong', 2 * END - 13.925, .9165, cover)
