from django.contrib import admin
from .models import DogEvent, DogSession


@admin.register(DogSession)
class DogSessionAdmin(admin.ModelAdmin):
    list_display = ('id', 'start_time', 'end_time', 'duration_display')
    list_filter = ('start_time', )


@admin.register(DogEvent)
class DogEventAdmin(admin.ModelAdmin):
    list_display = ('id', 'detected_at', 'confidence_pct', 'session', 'snapshot')
    list_filter = ('detected_at', )
    ordering = ('-detected_at', )
    readonly_fields = ('detected_at',)
