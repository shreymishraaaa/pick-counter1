#!/bin/zsh
# A private PostgreSQL just for this project (port 5440, data in database/pgdata).
# It does not touch any other PostgreSQL on this Mac.   Usage: scripts/db.sh start|stop|status
set -e
cd "${0:A:h}/.."
BIN=${PG_BIN:-/opt/homebrew/opt/postgresql@17/bin}
D="$PWD/database/pgdata"
case "$1" in
  start)
    if [[ ! -f "$D/PG_VERSION" ]]; then
      "$BIN/initdb" -D "$D" -U bagcount --auth=trust -E UTF8 --locale=C >/dev/null
      print "port = 5440\nlisten_addresses = '127.0.0.1'\nunix_socket_directories = ''\nshared_buffers = 64MB" >> "$D/postgresql.conf"
    fi
    "$BIN/pg_ctl" -D "$D" status >/dev/null || "$BIN/pg_ctl" -D "$D" -l "$D/server.log" -w start >/dev/null
    for db in bagcount bagcount_test; do
      "$BIN/psql" -h 127.0.0.1 -p 5440 -U bagcount -d postgres -tAc "select 1 from pg_database where datname='$db'" | grep -q 1 ||
        "$BIN/createdb" -h 127.0.0.1 -p 5440 -U bagcount $db
    done
    echo "PostgreSQL ready on 127.0.0.1:5440" ;;
  stop) "$BIN/pg_ctl" -D "$D" -m fast stop ;;
  status) "$BIN/pg_ctl" -D "$D" status ;;
  *) echo "usage: scripts/db.sh start|stop|status"; exit 1 ;;
esac
