"""
Reusable Pygame widgets: NeonButton, ToggleSwitch, Label, ConfidenceBar, FPSCounter.
"""

import pygame
from ui.theme import (
    BUTTON_NORMAL, BUTTON_HOVER, BUTTON_ACTIVE, BUTTON_TEXT,
    TOGGLE_ON, TOGGLE_OFF,
    CONFIDENCE_LOW, CONFIDENCE_MED, CONFIDENCE_HIGH,
    TEXT_WHITE, TEXT_DIM, TEXT_ACCENT,
    FONT_SIZE_BUTTON, FONT_SIZE_LABEL, FONT_SIZE_SMALL,
    GLOW_ALPHA,
)


class NeonButton:
    """A glowing push-button."""

    def __init__(self, x, y, w, h, label, font=None):
        self.rect = pygame.Rect(x, y, w, h)
        self.label = label
        self.font = font
        self._hovered = False
        self._active = False

    def set_active(self, active: bool):
        self._active = active

    def draw(self, surface: pygame.Surface, font: pygame.font.Font = None):
        f = font or self.font
        if self._active:
            color = BUTTON_ACTIVE
        elif self._hovered:
            color = BUTTON_HOVER
        else:
            color = BUTTON_NORMAL

        # Glow background
        glow_surf = pygame.Surface((self.rect.w + 8, self.rect.h + 8), pygame.SRCALPHA)
        pygame.draw.rect(
            glow_surf, (*color, GLOW_ALPHA),
            (0, 0, self.rect.w + 8, self.rect.h + 8),
            border_radius=10,
        )
        surface.blit(glow_surf, (self.rect.x - 4, self.rect.y - 4))

        # Button body
        pygame.draw.rect(surface, color, self.rect, border_radius=8)
        pygame.draw.rect(surface, TEXT_ACCENT, self.rect, width=2, border_radius=8)

        # Label
        if f:
            txt = f.render(self.label, True, BUTTON_TEXT)
            tx = self.rect.x + (self.rect.w - txt.get_width()) // 2
            ty = self.rect.y + (self.rect.h - txt.get_height()) // 2
            surface.blit(txt, (tx, ty))

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Return True if the button was clicked."""
        if event.type == pygame.MOUSEMOTION:
            self._hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                return True
        return False


class ToggleSwitch:
    """A sliding toggle switch with ON/OFF labels."""

    def __init__(self, x, y, w=70, h=30, label_on="ON", label_off="OFF", font=None):
        self.rect = pygame.Rect(x, y, w, h)
        self.label_on = label_on
        self.label_off = label_off
        self.font = font
        self.state = False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font = None):
        f = font or self.font
        color = TOGGLE_ON if self.state else TOGGLE_OFF
        pygame.draw.rect(surface, color, self.rect, border_radius=self.rect.h // 2)
        # Knob
        knob_r = self.rect.h // 2 - 4
        knob_x = (self.rect.right - knob_r - 6) if self.state else (self.rect.x + knob_r + 6)
        knob_y = self.rect.centery
        pygame.draw.circle(surface, TEXT_WHITE, (knob_x, knob_y), knob_r)
        # Label
        if f:
            lbl = self.label_on if self.state else self.label_off
            txt = f.render(lbl, True, TEXT_WHITE)
            surface.blit(txt, (self.rect.right + 10, self.rect.y + 4))

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Return True if toggled."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.state = not self.state
                return True
        return False


class Label:
    """Simple text label."""

    def __init__(self, x, y, text="", color=TEXT_WHITE, font=None):
        self.x = x
        self.y = y
        self.text = text
        self.color = color
        self.font = font

    def draw(self, surface: pygame.Surface, font: pygame.font.Font = None):
        f = font or self.font
        if f:
            txt = f.render(self.text, True, self.color)
            surface.blit(txt, (self.x, self.y))


class ConfidenceBar:
    """Horizontal bar showing AI confidence 0-100 %."""

    def __init__(self, x, y, w=200, h=18):
        self.rect = pygame.Rect(x, y, w, h)
        self.value = 0.0  # 0.0 - 1.0
        self.us_counts = {2: 0, 3: 0}
        self.them_counts = {2: 0, 3: 0}

    def draw(self, surface: pygame.Surface, font: pygame.font.Font = None):
        # Background
        pygame.draw.rect(surface, (20, 25, 50), self.rect, border_radius=4)
        # Fill
        fill_w = int(self.rect.w * min(self.value, 1.0))
        if self.value < 0.35:
            color = CONFIDENCE_LOW
        elif self.value < 0.7:
            color = CONFIDENCE_MED
        else:
            color = CONFIDENCE_HIGH
        if fill_w > 0:
            fill_rect = pygame.Rect(self.rect.x, self.rect.y, fill_w, self.rect.h)
            pygame.draw.rect(surface, color, fill_rect, border_radius=4)
        # Border
        pygame.draw.rect(surface, TEXT_DIM, self.rect, width=1, border_radius=4)
        # Text
        if font:
            pct = f"{int(self.value * 100)}%"
            txt = font.render(pct, True, TEXT_WHITE)
            surface.blit(txt, (self.rect.right + 8, self.rect.y))
            
            # Draw counts below the bar
            us_txt = f"Us   [2s: {self.us_counts.get(2,0)} | 3s: {self.us_counts.get(3,0)}]"
            them_txt = f"Them [2s: {self.them_counts.get(2,0)} | 3s: {self.them_counts.get(3,0)}]"
            
            u_surf = font.render(us_txt, True, (156, 188, 255)) # soft cyan
            t_surf = font.render(them_txt, True, (255, 156, 188)) # soft pink
            
            surface.blit(u_surf, (self.rect.x, self.rect.bottom + 8))
            surface.blit(t_surf, (self.rect.x, self.rect.bottom + 24))


class FPSCounter:
    """Displays FPS values."""

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.vision_fps = 0.0
        self.ai_fps = 0.0
        self.ui_fps = 0.0

    def draw(self, surface: pygame.Surface, font: pygame.font.Font):
        lines = [
            f"UI:  {self.ui_fps:5.1f} FPS",
            f"Vision: {self.vision_fps:5.1f} FPS",
            f"AI:  {self.ai_fps:5.1f} FPS",
        ]
        for i, line in enumerate(lines):
            txt = font.render(line, True, TEXT_DIM)
            surface.blit(txt, (self.x, self.y + i * 20))
