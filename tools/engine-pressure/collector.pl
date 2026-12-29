# One small snapshot per second of this container's OWN memory cgroup (v2). Runs beside the engine, never controls it.
# perl-base only (the engine image has no Python): no extra modules, no child processes, no network.
# Usage: collector.pl DIRECTORY ENGINE_PID [CGROUP_ROOT CGROUP_FILE]   (the last two are for tests)
use strict;
use warnings;
use Fcntl qw(:DEFAULT :flock :mode);
use POSIX ();

my ($dir, $engine, $root, $self) = @ARGV;
$root = '/sys/fs/cgroup' unless defined $root;
$self = '/proc/self/cgroup' unless defined $self;
my ($name, $temp, $lock) = ('pressure.json', '.pressure.tmp', '.lock');
my $noted = '';

sub note {    # fixed codes only, and only when the state changes
    my ($code) = @_;
    print STDERR "engine-pressure: $code\n" if $code ne $noted;
    $noted = $code;
}
sub quit { note($_[0]); exit 1 }

# CLOCK_MONOTONIC is not in /proc (/proc/uptime also counts suspended time), and perl-base has no Time::HiRes.
my %numbers = (x86_64 => 228, aarch64 => 113);
my $call = $numbers{(POSIX::uname())[4]};
quit('unsupported_platform') unless $call && length(pack('l!', 0)) == 8;
sub clock_ms {
    my $buffer = "\0" x 16;
    return undef if syscall($call, $_[0], $buffer) != 0;
    my ($seconds, $nanos) = unpack('l!l!', $buffer);
    return $seconds * 1000 + int($nanos / 1_000_000);
}

sub slurp {
    my ($path) = @_;
    sysopen(my $in, $path, O_RDONLY | O_NONBLOCK) or return undef;
    my $text = '';
    while (length($text) < 65536) {
        my $got = sysread($in, $text, 8192, length $text);
        return undef unless defined $got;
        last unless $got;
    }
    return $text;
}
sub whole { return defined $_[0] && $_[0] =~ /\A([0-9]{1,18})\n?\z/ ? $1 + 0 : undef }

# The start time tells the engine apart from a later process with the same PID. exec keeps both.
sub born {
    my $text = slurp("/proc/$engine/stat");
    return undef unless defined $text && $text =~ /.*\)\s+(.*)/s;
    my @field = split ' ', $1;
    return $field[0] =~ /[ZX]/ ? undef : $field[19];
}

sub own_group {
    my $text = slurp($self);
    return undef unless defined $text && $text =~ /^0::(\/.*)$/m;
    my $path = $1;
    return undef if $path =~ /(?:\A|\/)\.\.(?:\/|\z)/;    # outside the visible namespace
    return $path eq '/' ? $root : $root . $path;
}

sub measure {    # a missing or unreadable value is left out, never written as zero
    my $group = own_group();
    return undef unless defined $group;
    my %found;
    $found{current} = whole(slurp("$group/memory.current"));
    return undef unless defined $found{current};    # v1, host root or read error: unknown
    $found{limit} = whole(slurp("$group/memory.max"));    # "max" is unlimited and is omitted
    for (['memory.stat', qw(anon file)], ['memory.events', qw(high max oom oom_kill)]) {
        my ($file, @keys) = @$_;
        my $text = slurp("$group/$file");
        next unless defined $text;
        for my $key (@keys) {
            $found{$key} = whole($1) if $text =~ /^\Q$key\E (\S+)$/m;
        }
    }
    my $text = slurp("$group/memory.pressure");
    $found{psi} = whole($1) if defined $text && $text =~ /^some .*\btotal=(\S+)$/m;
    delete $found{$_} for grep { !defined $found{$_} } keys %found;
    return \%found;
}

sub publish {
    my ($data) = @_;
    my $text = '{' . join(',', map { sprintf '"%s":%d', $_, $data->{$_} } sort keys %$data) . "}\n";
    return 0 if length($text) > 4096;
    unlink $temp;
    sysopen(my $out, $temp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0640) or return 0;
    my $sent = syswrite($out, $text);
    my $closed = close $out;
    return 1 if defined $sent && $sent == length($text) && $closed && rename($temp, $name);
    unlink $temp;
    return 0;
}

my $stop = 0;
$SIG{$_} = sub { $stop = 1 } for qw(TERM INT HUP);
$SIG{PIPE} = 'IGNORE';
umask 0027;

quit('bad_arguments') unless defined $dir && $dir =~ /\A\// && defined $engine && $engine =~ /\A[1-9][0-9]*\z/;
my @info = lstat $dir;
quit('no_directory') unless @info && S_ISDIR($info[2]);
quit('wrong_owner') unless $info[4] == $>;
quit('unsafe_mode') if $info[2] & 0022;
quit('no_directory') unless chdir $dir;

# One writer. The lock dies with its process, so a killed collector never blocks the next start.
sysopen(my $held, $lock, O_RDWR | O_CREAT | O_NOFOLLOW, 0600) or quit('not_writable');
flock($held, LOCK_EX | LOCK_NB) or quit('second_writer');
unlink $name, $temp;

my $first = born();
quit('no_engine') unless defined $first;
my $generation = clock_ms(0);
quit('no_clock') unless defined $generation && defined clock_ms(1);
# A wall clock set back must not repeat a generation while the reader still has the same directory open.
sysread($held, my $previous, 32);
$previous = whole($previous);
$generation = $previous + 1 if defined $previous && $previous >= $generation;
sysseek($held, 0, 0);
truncate($held, 0);
syswrite($held, "$generation\n") or quit('not_writable');

my $seq = 0;
while (!$stop) {
    my $now = born();
    last unless defined $now && $now == $first;
    my $at = clock_ms(1);    # before the reads, so the reported age is never too low
    my $data = measure();
    if ($data && defined $at) {
        my $done = publish({ %$data, version => 1, generation => $generation, seq => ++$seq, at_ms => $at });
        note($done ? 'ok' : 'write_failed');
    } else {
        unlink $name;    # unknown now: do not leave an older value that looks current
        note('cgroup_unavailable');
    }
    select(undef, undef, undef, 1) unless $stop;    # never catches up on missed samples
}
unlink $name, $temp;
